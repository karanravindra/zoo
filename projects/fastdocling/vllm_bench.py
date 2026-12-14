# /// script
# requires-python = ">=3.12"
# dependencies = ["vllm", "datasets", "pillow", "transformers==5.23.0"]
#
# [tool.uv]
# prerelease = "allow"
# extra-index-url = ["https://wheels.vllm.ai/nightly"]
# index-strategy = "unsafe-best-match"
# ///
"""vLLM throughput worker for `cli.py vllm-bench`: batch-1 decoding of the benchmark pages, plain or with a vLLM drafter: the
n-gram one, or `mtp`, the 3 multi-token-prediction heads that ship in the granite-docling-v2 checkpoints (IBM's own speed-up, the
number a trained drafter has to beat). Pages on the v2 models run on the route their density router picks, as in generate.py.

Runs in its own uv environment (the inline dependencies above, as in generate.py) with one engine per invocation; the
PrepareConfig-style JSON argument comes from the CLI. Each page is timed twice, a full request and a 1-token request, so decode
time is the difference (prefill and the vision encoder cancel).
"""

import json
import sys
import time

import torch
from pages import is_v2, load_pages
from transformers import AutoModelForImageTextToText, AutoProcessor
from vllm import LLM, SamplingParams


@torch.inference_mode()
def route(router, processor, image) -> dict:
    if router is None:
        return {}
    x = processor.image_processor(images=[[image]], return_tensors="pt")
    fine = bool(router.predict_fine_route(x["pixel_values"].to("cuda"), x["pixel_attention_mask"].to("cuda"))[0])
    return {"mm_processor_kwargs": {"fine_route": fine}}


def main(cfg: dict) -> None:
    processor = AutoProcessor.from_pretrained(cfg["target"])
    v2 = is_v2(cfg["target"])
    spec = None
    if cfg["spec"] == "ngram":
        spec = {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}
    elif cfg["spec"] == "mtp":
        spec = {"method": "mtp", "num_speculative_tokens": 3}
    router = None
    if v2:  # the target's vision encoder and density router, before the engine (see generate.py)
        router = AutoModelForImageTextToText.from_pretrained(cfg["target"], dtype=torch.bfloat16).model
        router.text_model = None
        router = router.to("cuda").eval()
    llm = LLM(model=cfg["target"], gpu_memory_utilization=cfg["gpu_memory_utilization"], limit_mm_per_prompt={"image": 1},
              max_model_len=cfg["max_model_len"], speculative_config=spec, enable_prefix_caching=False,
              **({"model_impl": "transformers"} if v2 else {}))
    full = SamplingParams(temperature=0.0, max_tokens=cfg["max_new_tokens"])
    one = SamplingParams(temperature=0.0, max_tokens=1)
    records = []
    for task in cfg["tasks"]:
        images, prompt = load_pages(task, cfg["data"], cfg["n_pages"], cfg["target"], cfg["prompt"])
        text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                                             add_generation_prompt=True)
        reqs = [{"prompt": text, "multi_modal_data": {"image": im}, **route(router, processor, im)} for im in images]
        llm.generate(reqs[0], one, use_tqdm=False)  # warm-up
        llm.generate(reqs[0], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        tokens = prefill = total = 0.0
        for r in reqs:
            t0 = time.perf_counter()
            llm.generate(r, one, use_tqdm=False)
            t1 = time.perf_counter()
            out = llm.generate(r, full, use_tqdm=False)
            t2 = time.perf_counter()
            tokens += len(out[0].outputs[0].token_ids)
            prefill += t1 - t0
            total += t2 - t1
        decode = max(total - prefill, 1e-9)
        records.append(dict(task=task, spec=cfg["spec"], pages=len(reqs), tokens=int(tokens), decode_tok_s=tokens / decode,
                            e2e_tok_s=tokens / total))
        print(records[-1], flush=True)
    with open(cfg["out"], "w") as f:
        json.dump(records, f, indent=2)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
