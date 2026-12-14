"""Self-distillation worker for `cli.py prepare --backend hf`: the same cache as generate.py (image PNG bytes, the target's greedy
response token ids, the page's image route), generated with plain transformers in the project's own env, so it runs on a Mac (MPS)
or CPU as well as CUDA. Batched per image route with left padding. Orders of magnitude slower than vLLM: use it for small caches and
to check the pipeline, not for 100M tokens. Not meant to be run by hand; `cli.py prepare` passes the PrepareConfig as one JSON argument."""

import io
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from pages import is_v2, save_shard, write_manifest
from transformers import AutoModelForImageTextToText, AutoProcessor

from zoo.utils.device import get_device


def main(cfg: dict) -> None:
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    v2 = is_v2(cfg["target"])
    device = get_device()
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    processor = AutoProcessor.from_pretrained(cfg["target"])
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(cfg["target"], dtype=dtype).eval().to(device)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg["prompt"]}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)

    @torch.inference_mode()
    def fine_route(image) -> bool:
        if not v2:
            return False
        x = processor.image_processor(images=[[image]], return_tensors="pt")
        return bool(model.model.predict_fine_route(x["pixel_values"].to(device, dtype), x["pixel_attention_mask"].to(device))[0])

    @torch.inference_mode()
    def generate(images: list, fine: bool) -> list[tuple[list[int], str]]:
        enc = processor(text=[prompt] * len(images), images=[[im] for im in images], padding=True, return_tensors="pt",
                        **({"fine_route": True} if fine else {}))
        enc = {k: v.to(device) for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(dtype)
        new = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=False)[:, enc["input_ids"].shape[1]:]
        res = []
        for row in new.tolist():
            n = next((i + 1 for i, t in enumerate(row) if t in eos), None)  # up to and including the first end token
            res.append((row[:n], "stop") if n else (row, "length"))
        return res

    shards, chunk, done, tokens, t0 = [], [], 0, 0, time.perf_counter()

    def flush():
        nonlocal chunk, done, tokens
        if not chunk:
            return
        fine = [fine_route(im) for im in chunk]
        results = [None] * len(chunk)
        for route in (False, True):
            idx = [i for i, f in enumerate(fine) if f == route]
            for s in range(0, len(idx), cfg["batch_size"]):
                part = idx[s : s + cfg["batch_size"]]
                for i, r in zip(part, generate([chunk[i] for i in part], route)):
                    results[i] = r
        rows = []
        for im, f, (toks, finish) in zip(chunk, fine, results):
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            rows.append({"image": buf.getvalue(), "tokens": toks, "finish": finish, "fine": f})
        shards.append(save_shard(out, len(shards), rows))
        done += len(rows)
        tokens += sum(len(r["tokens"]) for r in rows)
        chunk = []
        print(f"{done}/{cfg['n_pages']} pages, {tokens / 1e6:.2f}M response tokens, {sum(r['fine'] for r in rows)} of the last "
              f"{len(rows)} on the fine route, {tokens / (time.perf_counter() - t0):.1f} tok/s overall", flush=True)

    stream = load_dataset(cfg["dataset"], split=cfg["split"], streaming=True)
    for ex in stream:
        chunk.append(ex[cfg["image_column"]].convert("RGB"))
        if len(chunk) == cfg["shard_size"] or done + len(chunk) >= cfg["n_pages"]:
            flush()
        if done >= cfg["n_pages"] or (cfg["n_tokens"] and tokens >= cfg["n_tokens"]):
            break
    flush()
    if not done:
        raise ValueError("the input dataset produced no pages")
    write_manifest(out, cfg, done, shards)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
