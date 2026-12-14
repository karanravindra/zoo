# /// script
# requires-python = ">=3.12"
# dependencies = ["vllm", "datasets", "pillow", "pyarrow", "transformers==5.23.0"]
#
# [tool.uv]
# prerelease = "allow"
# extra-index-url = ["https://wheels.vllm.ai/nightly"]
# index-strategy = "unsafe-best-match"
# ///
"""Self-distillation worker for `cli.py prepare`: the target greedy-decodes page images in vLLM; image PNG bytes, the response token
ids and the page's image route are written as parquet shards.

The v2 models (granite-docling-v2-500m) pick the image route per page: a density router reads the vision features and chooses 64
or 256 image tokens per tile. The model card runs it before generation and sends the choice to vLLM as `fine_route`; so does this,
with the router resident next to the engine (hence the lower gpu_memory_utilization), and the choice is stored (`fine`) so training
and benchmarks replay the very same image tokens. The 258M has no router: `fine` is always False.

Runs in its own uv environment (the inline dependencies above: the vLLM nightly the v2 model card asks for, with its pinned
transformers), not the project's: vLLM pins its own torch. Not meant to be run by hand; `cli.py prepare` passes the PrepareConfig as one JSON argument."""

import io
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from pages import is_v2, save_shard, write_manifest
from transformers import AutoModelForImageTextToText, AutoProcessor
from vllm import LLM, SamplingParams


def load_router(target: str):
    """The target's vision encoder and density router, nothing else (the model card's recipe)."""
    model = AutoModelForImageTextToText.from_pretrained(target, dtype=torch.bfloat16).model
    model.text_model = None
    return model.to("cuda").eval()


@torch.inference_mode()
def fine_route(router, processor, image) -> bool:
    x = processor.image_processor(images=[[image]], return_tensors="pt")
    return bool(router.predict_fine_route(x["pixel_values"].to("cuda"), x["pixel_attention_mask"].to("cuda"))[0])


def main(cfg: dict) -> None:
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    v2 = is_v2(cfg["target"])
    processor = AutoProcessor.from_pretrained(cfg["target"])
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg["prompt"]}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    router = load_router(cfg["target"]) if v2 else None  # before the engine, which then claims its share of the GPU
    llm = LLM(model=cfg["target"], gpu_memory_utilization=cfg["gpu_memory_utilization"], limit_mm_per_prompt={"image": 1},
              max_model_len=cfg["max_model_len"], **({"model_impl": "transformers"} if v2 else {}))
    sampling = SamplingParams(temperature=0.0, max_tokens=cfg["max_new_tokens"])
    shards = []
    stream = load_dataset(cfg["dataset"], split=cfg["split"], streaming=True)
    chunk, done, tokens = [], 0, 0

    def flush():
        nonlocal chunk, done, tokens
        if not chunk:
            return
        fine = [fine_route(router, processor, im) if v2 else False for im in chunk]
        reqs = [{"prompt": prompt, "multi_modal_data": {"image": im}, **({"mm_processor_kwargs": {"fine_route": f}} if v2 else {})}
                for im, f in zip(chunk, fine)]
        outs = llm.generate(reqs, sampling)
        if len(outs) != len(chunk):
            raise RuntimeError(f"expected {len(chunk)} generated pages, got {len(outs)}")
        rows = []
        for im, f, o in zip(chunk, fine, outs):
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            rows.append({"image": buf.getvalue(), "tokens": list(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                         "fine": f})
        shards.append(save_shard(out, len(shards), rows))
        done += len(rows)
        tokens += sum(len(r["tokens"]) for r in rows)
        chunk = []
        print(f"{done}/{cfg['n_pages']} pages, {tokens / 1e6:.1f}M response tokens, {sum(r['fine'] for r in rows)} of the last {len(rows)} on the fine route", flush=True)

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


if __name__ == "__main__":  # also needed because the router uses the GPU before vLLM starts its engine process
    main(json.loads(sys.argv[1]))
