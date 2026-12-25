"""Data preparation in three independent stages, each cached under `<DATA_ROOT>/gpt/`, so a new vocabulary never re-downloads
and a data mix never re-encodes:

  download   raw/<source>/{train,validation}/shard_NNNN.txt + meta.json
             Documents of one source, joined by the end-of-text string, `shard_mb` megabytes per file. The training text is
             enough for `--tokens` tokens at a 4,096 vocabulary (the smallest, so the most tokens per byte); a larger
             vocabulary encodes the same text into fewer tokens. The validation documents are the first `val_docs` of the
             source (or its own validation split) and are the same for every tokenizer, so bits per byte compare across vocabularies.
  tokenizer  tokenizers/<name>/tokenizer-<V>.json + meta.json
             One byte-level BPE of the largest size, trained on a byte-balanced sample of the sources. The smaller sizes are
             its prefixes (BPE adds one merge per token, so the first V - 259 merges are the V-token tokenizer). ids 256, 257, 258
             are <|endoftext|>, <|im_start|>, <|im_end|>.
  encode     tokens/<name>-<V>/<source>/{tokenizer.json, train, validation}
             Token shards (`zoo.data.text`: uint16, or uint32 above 65,536), every document followed by one end-of-text id;
             meta.json has the shards, the token count, the UTF-8 byte count of the raw text, the document count and the special ids.

A mix of sources is not a corpus: `pretrain --mix a=0.6,b=0.4` draws windows from the encoded sources (`data.MixSampler`).

Bits per byte needs tokens per byte. The token count includes the end-of-text tokens (the loss is averaged over them too, so
tokens and loss cover the same stream); the byte count is the document text only, so the delimiters' cost is charged to the text.
"""

from __future__ import annotations

import json
import hashlib
import re
import shutil
import sqlite3
import unicodedata
from contextlib import ExitStack
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice, takewhile
from pathlib import Path

import gigatoken as gt
import numpy as np
from config import DownloadConfig, EncodeConfig, TokenizerConfig
from data import EOT, IM_END, IM_START, SPECIALS, raw_dir, raw_root, tokenizer_dir, tokens_dir

from zoo.artifacts import publish_build, staged_build, write_json
from zoo.data.text import write_token_corpus

N_BASE = 256 + len(SPECIALS)  # byte tokens and the specials: merge k is token N_BASE + k


def chat_text(row: dict) -> str:
    """A conversation as the chat template an SFT stage would use: <|im_start|>role, newline, content, <|im_end|>, newline."""
    turns = [f"{IM_START}{m['role']}\n{m['content'].replace(IM_START, '').replace(IM_END, '')}{IM_END}\n" for m in row["messages"]]
    return "".join(turns)


@dataclass(frozen=True)
class Source:
    hub: str  # Hub dataset id
    name: str | None = None  # its config name
    text: str = "text"  # column with the document text
    split: str = "train"
    val_split: str | None = None  # None: hold the first `val_docs` of the train split out instead
    val_docs: int = 3000
    shuffle: bool = False  # a seeded buffer shuffle of the stream (a source stored in a sorted order)
    min_chars: int = 0  # shorter documents (stubs, disambiguation pages) are skipped
    render: Callable[[dict], str] | None = None  # row -> text (default: the `text` column)
    keep_chat: bool = False  # the text has <|im_start|> / <|im_end|> markers that must survive (only the end-of-text string is stripped)
    decontaminate: bool = False  # drop documents that are, or copy, WikiText-103's validation or test articles


FINEWEB_EDU = Source("HuggingFaceFW/fineweb-edu", name="sample-10BT", val_docs=5000)
SOURCES: dict[str, Source] = {
    "fineweb-edu": FINEWEB_EDU,
    "fineweb-edu-5b": FINEWEB_EDU,  # the same stream, so the same validation documents and the same first training documents, kept apart so that a longer download (`--tokens`) leaves `fineweb-edu` and the sizes encoded from it alone
    "fineweb-edu-100bt": Source("HuggingFaceFW/fineweb-edu", name="sample-100BT", val_docs=5000),
    "wiki": Source("wikimedia/wikipedia", name="20231101.en", shuffle=True, min_chars=1000, render=lambda r: f"{r['title']}\n\n{r['text']}", decontaminate=True),
    "code": Source("codeparrot/codeparrot-clean", text="content", min_chars=200),  # Python files from GitHub
    "math": Source("HuggingFaceTB/finemath", name="finemath-4plus"),
    "books": Source("emozilla/pg19", val_split="validation", val_docs=50),  # Project Gutenberg; its own test split is the `pg19` eval, so none of it is trained on
    "chat": Source("HuggingFaceTB/smoltalk", name="all", render=chat_text, keep_chat=True),
}


def parse_mix(spec: str) -> dict[str, float]:
    """"a=0.6,b=0.4" -> {"a": 0.6, "b": 0.4}; a bare name has weight 1. Sources must be known and the weights positive."""
    mix: dict[str, float] = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, w = part.partition("=")
        if name not in SOURCES and not (re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) and (raw_dir(name) / "meta.json").is_file()):
            raise SystemExit(f"unknown source {name!r}: one of {', '.join(SOURCES)}")
        mix[name] = float(w) if w else 1.0
        if mix[name] <= 0:
            raise SystemExit(f"weight of {name} must be positive, not {mix[name]}")
    if not mix:
        raise SystemExit("the mix is empty")
    if "fineweb-edu-100bt" in mix and ({"fineweb-edu", "fineweb-edu-5b"} & mix.keys()):
        raise SystemExit("FineWeb-Edu sample-10BT is nested in sample-100BT; do not mix them")
    return mix


def byte_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable unicode char map, as used by byte-level BPE tokenizer.json files."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = keep[:], 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(keep, map(chr, chars)))


def to_tokenizer_json(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]) -> dict:
    """tokenizer.json (byte-level BPE, GPT-2 pre-tokenization) from `gigatoken.train_bpe`'s vocab and merges."""
    m = byte_unicode()
    specials = {s.encode(): s for s in SPECIALS}
    enc = lambda b: specials[b] if b in specials else "".join(m[x] for x in b)  # noqa: E731
    added = [
        {"id": i, "content": specials[b], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for i, b in sorted(vocab.items())
        if b in specials
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
            "vocab": {enc(b): i for i, b in vocab.items()},
            "merges": [f"{enc(a)} {enc(b)}" for a, b in merges],
        },
    }  # fmt: skip


def truncate_bpe(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], size: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """The `size`-token tokenizer that training on the same text would have made: the tokens below `size` and the merges that
    made them. Needs merge k to have made token N_BASE + k, which it checks."""
    if not N_BASE <= size <= len(vocab):
        raise ValueError(f"size {size} outside [{N_BASE}, {len(vocab)}]")
    n = size - N_BASE
    for k, (a, b) in enumerate(merges[:n]):
        if vocab[N_BASE + k] != a + b:
            raise ValueError(f"merge {k} does not make token {N_BASE + k}: the vocabulary is not in merge order")
    return {i: b for i, b in vocab.items() if i < size}, merges[:n]


class Decontaminator:
    """Finds documents that are, or copy, the WikiText-103 validation or test articles (what the `wikitext` eval scores)."""

    def __init__(self, ngram: int = 13, max_overlap: int = 3) -> None:
        from datasets import load_dataset  # not at the top: `cli.py` imports this module for `ImportSources`

        self.n, self.max_overlap = ngram, max_overlap
        lines: list[str] = []
        for split in ("validation", "test"):
            lines += load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]
        self.titles = {m.group(1).strip().lower() for line in lines if (m := re.fullmatch(r"\s*= ([^=].*?) =\s*", line))}
        self.ref = np.unique(ngram_hashes(words("\n".join(lines)), ngram))
        print(f"decontamination: {len(self.titles)} article titles and {len(self.ref):,} {ngram}-grams of WikiText-103's validation and test text")
        self.dropped_title = self.dropped_overlap = 0

    def overlap(self, text: str) -> int:
        """How many of the text's n-grams are in the reference (a lookup in the sorted array: `np.isin` sorts it again on every call, 1,400 times slower per article)."""
        h = ngram_hashes(words(text), self.n)
        i = np.searchsorted(self.ref, h)
        i[i == len(self.ref)] = 0
        return int((self.ref[i] == h).sum())

    def keep(self, title: str, text: str) -> bool:
        if title.strip().lower() in self.titles:
            self.dropped_title += 1
            return False
        if self.overlap(text) >= self.max_overlap:
            self.dropped_overlap += 1
            return False
        return True


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def ngram_hashes(ws: list[str], n: int) -> np.ndarray:
    """A 64-bit hash of every run of `n` consecutive words (a rolling polynomial over the words' hashes; within one process only)."""
    if len(ws) < n:
        return np.empty(0, np.uint64)
    h = np.fromiter(map(hash, ws), np.int64, len(ws)).astype(np.uint64)
    out = np.zeros(len(ws) - n + 1, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            out = out * np.uint64(1099511628211) + h[k : len(ws) - n + 1 + k]
    return out


def documents(source: Source, split: str, drop: Decontaminator | None = None, seed: int = 0) -> Iterator[str]:
    """The source's documents as text, streamed (nothing is cached by the `datasets` library)."""
    from datasets import load_dataset  # not at the top: `cli.py` imports this module for `ImportSources`

    ds = load_dataset(source.hub, source.name, split=split, streaming=True)
    if source.shuffle and split == source.split:
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
    for row in ds:
        text = source.render(row) if source.render else row[source.text]
        if len(text) < source.min_chars:
            continue
        if drop is not None and not drop.keep(row.get("title", ""), text):
            continue
        yield text


class TextShards:
    """Text files `shard_NNNN.txt` in `dir`, documents joined by the end-of-text string."""

    def __init__(self, dir: Path, shard_bytes: int, strip: tuple[str, ...] = tuple(SPECIALS)) -> None:
        self.dir, self.shard_bytes, self.strip = dir, shard_bytes, strip
        self.paths: list[Path] = []
        self.docs = self.bytes = 0  # documents kept and their UTF-8 bytes
        dir.mkdir(parents=True, exist_ok=True)

    def add(self, texts: Iterable[str]) -> None:
        """Append documents (empty ones dropped, the `strip` strings removed from the text), starting a new file
        whenever the current one reaches `shard_bytes`. A partial shard is closed at the end of the iterable."""
        buf: list[str] = []
        size = 0

        def flush() -> None:
            nonlocal size
            if buf:
                self.paths.append(self.dir / f"shard_{len(self.paths):04d}.txt")
                self.paths[-1].write_text(EOT.join(buf), encoding="utf-8")
                buf.clear()
                size = 0

        for text in texts:
            for s in self.strip:
                text = text.replace(s, "")
            if not text.strip():
                continue
            n = len(text.encode("utf-8"))
            buf.append(text)
            size += n
            self.docs, self.bytes = self.docs + 1, self.bytes + n
            if size >= self.shard_bytes:
                flush()
        flush()


def token_chunks(tok: gt.Tokenizer, shards: list[Path], eot_id: int) -> Iterator[np.ndarray]:
    """Per text shard: gigatoken reads the file, splits on the separator and encodes every document in parallel."""
    import awkward as ak

    for path in shards:
        docs = tok.encode_files(gt.TextFileSource([path], separator=EOT.encode()))
        flat = ak.to_numpy(ak.flatten(docs)).astype(np.int64)
        ends = np.cumsum(ak.to_numpy(ak.num(docs)))
        yield np.insert(flat, ends, eot_id)  # one end-of-text after every document


def train_bpe(paths: list[Path], size: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    return gt.train_bpe(gt.TextFileSource(paths, separator=EOT.encode()), size, SPECIALS)


def load_raw_meta(source: str) -> dict:
    path = raw_dir(source) / "meta.json"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: run `uv run projects/gpt/cli.py download --source {source}` first")
    return json.loads(path.read_text())


def raw_shards(source: str, split: str) -> list[Path]:
    meta = load_raw_meta(source)
    return [raw_dir(source) / f for f in meta[split]["files"]]


# ---- download ---------------------------------------------------------------------------------------------------------------


def download_source(cfg: DownloadConfig) -> None:
    source, root = SOURCES[cfg.source], raw_root(cfg.source)
    if cfg.source == "fineweb-edu-100bt":
        raise SystemExit("Use the audited local manifest importer (`cli.py import-sources`) for fineweb-edu-100bt; the legacy downloader cannot pin its revision.")
    if not cfg.force and (root / "current").is_symlink() and (raw_dir(cfg.source) / "meta.json").is_file():
        print(f"{raw_dir(cfg.source)} already downloaded (use --force to download again)")
        return
    shard_bytes = cfg.shard_mb << 20
    with staged_build(root) as stage:
        drop = Decontaminator() if source.decontaminate else None
        strip = tuple(s for s in SPECIALS if not (source.keep_chat and s != EOT))
        train_docs = documents(source, source.split, drop, cfg.seed)
        val = TextShards(stage / "validation", shard_bytes, strip)
        val_docs = documents(source, source.val_split, drop, cfg.seed) if source.val_split else islice(train_docs, source.val_docs)
        val.add(val_docs)
        if source.val_split:
            val_docs.close()
        train = TextShards(stage / "train", shard_bytes, strip)

        # how much text makes `tokens` tokens at 4,096: a throwaway BPE of that size on the first `sample_mb` megabytes
        train.add(takewhile(lambda _: train.bytes < cfg.sample_mb << 20, train_docs))
        vocab, merges = train_bpe(train.paths, 4096)
        (stage / "sample-tokenizer.json").write_text(json.dumps(to_tokenizer_json(vocab, merges), ensure_ascii=False))
        tok = gt.Tokenizer(stage / "sample-tokenizer.json")
        eot_id = next(i for i, b in vocab.items() if b == EOT.encode())
        rate = sum(len(c) for c in token_chunks(tok, train.paths, eot_id)) / train.bytes
        (stage / "sample-tokenizer.json").unlink()
        budget = int(cfg.slack * cfg.tokens / rate)
        print(f"{cfg.source}: {rate:.3f} tokens/byte at 4,096 on {train.docs:,} documents: reading {budget:,} bytes of text for {cfg.tokens:,} tokens")
        train.add(takewhile(lambda _: train.bytes < budget, train_docs))
        train_docs.close()  # an unfinished stream left to the interpreter's shutdown crashes it (pyarrow's threads)
        if train.bytes < budget:
            print(f"WARNING: {cfg.source} ran out at {train.bytes:,} of {budget:,} bytes")
        files = lambda t: {"docs": t.docs, "bytes": t.bytes, "files": [str(p.relative_to(stage)) for p in t.paths]}  # noqa: E731
        meta = {"source": cfg.source, "hub": source.hub, "name": source.name, "tokens_at_4096": cfg.tokens, "train": files(train), "validation": files(val), "seed": cfg.seed}
        if drop is not None:
            meta["dropped"] = {"title": drop.dropped_title, "overlap": drop.dropped_overlap}
        write_json(stage / "meta.json", meta)
        publish_build(root, stage)
    print(f"Wrote {raw_dir(cfg.source)}: {train.docs:,} training documents, {train.bytes:,} bytes; {val.docs:,} validation documents, {val.bytes:,} bytes")


# ---- tokenizer --------------------------------------------------------------------------------------------------------------


def sample_text(weights: dict[str, float], total_bytes: int, out: Path, shard_bytes: int) -> TextShards:
    """A text sample whose sources have the given byte shares: each source's first documents, up to its quota."""
    sample = TextShards(out, shard_bytes, strip=())
    for name, w in weights.items():
        quota = int(total_bytes * w / sum(weights.values()))
        got = 0
        for path in raw_shards(name, "train"):
            if got >= quota:
                break
            docs = path.read_text(encoding="utf-8").split(EOT)
            kept = []
            for d in docs:
                if got >= quota:
                    break
                kept.append(d)
                got += len(d.encode("utf-8"))
            sample.add(kept)
        if got < quota:
            print(f"WARNING: {name} has only {got:,} of its {quota:,} sample bytes")
    return sample


def train_tokenizers(cfg: TokenizerConfig) -> None:
    weights = {k: v for k, v in parse_mix(cfg.sources).items()}
    sizes = sorted(set(cfg.sizes))
    out = tokenizer_dir(cfg.name)
    if not cfg.force and (out / "meta.json").is_file():
        print(f"{out} already trained (use --force to train again)")
        return
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sample = sample_text(weights, cfg.sample_mb << 20, tmp / "sample", cfg.shard_mb << 20)
    print(f"training a {sizes[-1]}-token BPE on {sample.docs:,} documents, {sample.bytes:,} bytes of {', '.join(f'{k} {v:g}' for k, v in weights.items())}")
    vocab, merges = train_bpe(sample.paths, sizes[-1])
    assert len(vocab) == sizes[-1], (len(vocab), sizes[-1])
    shutil.rmtree(tmp / "sample")
    special_ids = {s: next(i for i, b in vocab.items() if b == s.encode()) for s in SPECIALS}
    assert sorted(special_ids.values()) == list(range(256, N_BASE)), special_ids
    rates: dict[str, dict[str, float]] = {}
    for size in sizes:
        v, m = truncate_bpe(vocab, merges, size)
        path = tmp / f"tokenizer-{size}.json"
        path.write_text(json.dumps(to_tokenizer_json(v, m), ensure_ascii=False))
        tok = gt.Tokenizer(path)
        assert tok.vocab_size == size and all(int(tok.encode(s)[0]) == i for s, i in special_ids.items())
        rates[str(size)] = {}
        for name in dict.fromkeys([*SOURCES, *weights]):
            if not (raw_dir(name) / "meta.json").is_file():
                continue
            n = sum(len(c) for c in token_chunks(tok, raw_shards(name, "validation"), special_ids[EOT]))
            rates[str(size)][name] = n / load_raw_meta(name)["validation"]["bytes"]
        print(f"{size}: tokens per byte " + ", ".join(f"{k} {v:.3f}" for k, v in rates[str(size)].items()))
    write_json(tmp / "meta.json", {"name": cfg.name, "sizes": sizes, "sources": weights, "sample_bytes": sample.bytes, "sample_docs": sample.docs, "special_tokens": special_ids, "validation_tokens_per_byte": rates})
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"Wrote {out}")


# ---- encode -----------------------------------------------------------------------------------------------------------------


def encode_source(cfg: EncodeConfig) -> None:
    tok_dir = tokenizer_dir(cfg.tokenizer)
    if not (tok_dir / "meta.json").is_file():
        raise SystemExit(f"{tok_dir} does not exist: run `uv run projects/gpt/cli.py tokenizer --name {cfg.tokenizer}` first")
    tmeta = json.loads((tok_dir / "meta.json").read_text())
    sizes = list(cfg.vocab) or tmeta["sizes"]
    names = list(cfg.sources) or [n for n in SOURCES if (raw_dir(n) / "meta.json").is_file()]
    special_ids, eot_id = tmeta["special_tokens"], tmeta["special_tokens"][EOT]
    for name in names:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise SystemExit(f"invalid source name {name!r}")
        load_raw_meta(name)
    for size in sizes:
        if size not in tmeta["sizes"]:
            raise SystemExit(f"{cfg.tokenizer} has sizes {tmeta['sizes']}, not {size}")
        tok = gt.Tokenizer(tok_dir / f"tokenizer-{size}.json")
        for name in names:
            out = tokens_dir(cfg.tokenizer, size, name)
            if not cfg.force and all((out / s / "meta.json").is_file() for s in ("train", "validation")):
                print(f"{out} already encoded (use --force to encode again)")
                continue
            raw = load_raw_meta(name)
            tmp = out.with_name(out.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            shutil.copyfile(tok_dir / f"tokenizer-{size}.json", tmp / "tokenizer.json")
            for split in ("train", "validation"):
                info = raw[split]
                extra = {"num_docs": info["docs"], "num_bytes": info["bytes"], "eot_id": eot_id, "special_tokens": special_ids, "tokens_include_eot": True, "source": name, "tokenizer": cfg.tokenizer, "source_metadata": raw}
                write_token_corpus(token_chunks(tok, raw_shards(name, split), eot_id), tmp, split, size, shard_tokens=cfg.shard_tokens, extra_meta=extra)
                groups = raw_dir(name) / split / "groups.json"
                if groups.is_file():
                    shutil.copyfile(groups, tmp / split / "groups.json")
                meta = json.loads((tmp / split / "meta.json").read_text())
                print(f"{cfg.tokenizer}-{size}/{name}/{split}: {meta['length']:,} tokens in {len(meta['shards'])} shards, {info['bytes']:,} bytes ({meta['length'] / info['bytes']:.3f} tokens/byte)")
            shutil.rmtree(out, ignore_errors=True)
            tmp.rename(out)


@dataclass
class ImportSources:
    """Import audited local JSONL sources from a JSON manifest.

    Sources specify name, category, revision, license, and files [{path, sha256}].
    Rows have text and a globally meaningful group plus provenance fields. Optional
    protected files have the same path/hash format and rows containing text.
    Paths are relative to the manifest. Group identities must join related works.
    Exact normalized matching is not a substitute for a near-duplicate audit.
    """

    manifest: Path  # source inventory
    seed: str = "gpt-source-v1"  # group split salt
    validation_fraction: float = 0.01  # fraction of groups held out
    shard_mb: int = 64  # approximate raw shard size


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalized_hash(text: str) -> str:
    for s in SPECIALS:
        text = text.replace(s, "")
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode()).hexdigest()


def _rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError("expected an object with string text")
            except ValueError as e:
                raise ValueError(f"{path}:{line_no}: {e}") from e
            yield row


def import_sources(cfg: ImportSources) -> None:
    """Import all sources together for cross-source exact deduplication."""
    if not 0 < cfg.validation_fraction < 1 or cfg.shard_mb < 1 or not cfg.seed:
        raise ValueError("validation_fraction must be in (0, 1), shard_mb positive, seed nonempty")
    path = cfg.manifest.resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("manifest needs a nonempty sources list")
    names = [s.get("name") for s in sources]
    if any(not isinstance(n, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", n) for n in names) or len(set(names)) != len(names):
        raise ValueError("source names must be unique safe identifiers")
    if any((raw_root(n) / "current").is_symlink() or (raw_root(n) / "meta.json").exists() for n in names):
        raise ValueError("refusing to overwrite an existing raw source")
    categories = {"fineweb-edu", "books", "reference", "documentation-qa", "code", "synthetic"}
    for s in sources:
        if s.get("category") not in categories or not s.get("license") or not isinstance(s.get("revision"), str) or s["revision"].lower() in {"", "main", "master", "latest"} or not s.get("files"):
            raise ValueError(f"{s['name']}: category, license, immutable revision and files required")
    for entry in [f for s in sources for f in s["files"]] + manifest.get("protected", []):
        p = (path.parent / entry["path"]).resolve()
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")) or _sha256_file(p) != entry["sha256"]:
            raise ValueError(f"missing or mismatched sha256: {p}")

    def split(row: dict) -> str:
        group = row.get("group")
        if not isinstance(group, str) or not group.strip():
            raise ValueError("each source row needs a nonempty globally meaningful group")
        h = hashlib.sha256((cfg.seed + "\0" + group).encode()).digest()
        return "validation" if int.from_bytes(h[:8], "big") < int(cfg.validation_fraction * 2**64) else "train"

    with ExitStack() as stack:
        stages = {n: stack.enter_context(staged_build(raw_root(n))) for n in names}
        db = sqlite3.connect(stages[names[0]] / "overlap.sqlite")
        stack.callback(db.close)
        db.execute("CREATE TABLE protected (hash TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE evaluation (hash TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE groups (source TEXT, split TEXT, id TEXT, PRIMARY KEY (source, split, id))")
        for entry in manifest.get("protected", []):
            for row in _rows((path.parent / entry["path"]).resolve()):
                db.execute("INSERT OR IGNORE INTO evaluation VALUES (?)", (_normalized_hash(row["text"]),))
        # Reserve validation before train, irrespective of manifest order.
        for s in sources:
            for entry in s["files"]:
                for row in _rows((path.parent / entry["path"]).resolve()):
                    if split(row) == "validation":
                        db.execute("INSERT OR IGNORE INTO protected VALUES (?)", (_normalized_hash(row["text"]),))
        db.commit()
        for s in sources:
            name, stage = s["name"], stages[s["name"]]
            writers = {part: TextShards(stage / part, cfg.shard_mb << 20) for part in ("train", "validation")}
            pending = {part: [] for part in writers}
            sizes = dict.fromkeys(writers, 0)
            dropped = {"empty": 0, "protected": 0, "duplicate": 0}
            with (stage / "provenance.jsonl").open("w", encoding="utf-8") as provenance:
                for entry in s["files"]:
                    for line_no, row in enumerate(_rows((path.parent / entry["path"]).resolve()), 1):
                        text = row["text"]
                        cleaned = text
                        for special in SPECIALS:
                            cleaned = cleaned.replace(special, "")
                        if not cleaned.strip():
                            dropped["empty"] += 1
                            continue
                        part, digest = split(row), _normalized_hash(text)
                        if db.execute("SELECT 1 FROM evaluation WHERE hash=?", (digest,)).fetchone() or (part == "train" and db.execute("SELECT 1 FROM protected WHERE hash=?", (digest,)).fetchone()):
                            dropped["protected"] += 1
                            continue
                        if db.execute("SELECT 1 FROM seen WHERE hash=?", (digest,)).fetchone():
                            dropped["duplicate"] += 1
                            continue
                        db.execute("INSERT INTO seen VALUES (?)", (digest,))
                        db.execute("INSERT OR IGNORE INTO groups VALUES (?, ?, ?)", (name, part, row["group"]))
                        pending[part].append(text)
                        sizes[part] += len(text.encode("utf-8"))
                        if sizes[part] >= cfg.shard_mb << 20:
                            writers[part].add(pending[part])
                            pending[part].clear()
                            sizes[part] = 0
                        provenance.write(json.dumps({"split": part, "input": entry["path"], "row": line_no, "sha256_normalized": digest, "metadata": {k: v for k, v in row.items() if k != "text"}}, ensure_ascii=False) + "\n")
            for part in writers:
                writers[part].add(pending[part])
                groups = db.execute("SELECT id FROM groups WHERE source=? AND split=? ORDER BY id", (name, part))
                with (stage / part / "groups.json").open("w", encoding="utf-8") as out:
                    out.write("[")
                    first = True
                    for (group,) in groups:
                        if not first:
                            out.write(",")
                        json.dump(group, out, ensure_ascii=False)
                        first = False
                    out.write("]\n")
                if first:
                    raise ValueError(f"{name}/{part} has no retained groups; adjust the inputs or split")
            files = lambda t: {"docs": t.docs, "bytes": t.bytes, "files": [str(p.relative_to(stage)) for p in t.paths]}  # noqa: E731
            write_json(stage / "meta.json", {"source": name, "category": s["category"], "revision": s["revision"], "license": s["license"], "source_manifest": manifest, "manifest_sha256": _sha256_file(path), "split_seed": cfg.seed, "validation_fraction": cfg.validation_fraction, "matching": "NFKC casefold whitespace normalized exact; no near-duplicate checks", "dropped": dropped, "train": files(writers["train"]), "validation": files(writers["validation"])})
        db.close()
        (stages[names[0]] / "overlap.sqlite").unlink()
        for name in names:
            publish_build(raw_root(name), stages[name])
    print(f"Imported {', '.join(names)}. Near-duplicate and benchmark audits remain required.")
