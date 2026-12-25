"""Terminal chat using the same template as SFT."""

import torch
from config import ChatConfig
from data import EOT, IM_END, IM_START, SPECIALS, load_tokenizer
from loading import ScoringModel, load_scoring_model
from posttrain.sft_data import chat_prompt, special_id

from zoo.utils.device import get_device


def generate_reply(
    model: ScoringModel, tok, prompt: list[int], max_new_tokens: int, *,
    temperature: float, top_k: int | None = None, repetition_penalty: float = 1.0,
) -> tuple[str, bool]:
    device = model.net.tok_emb.weight.device
    eos = special_id(tok, IM_END)
    x = torch.tensor([prompt], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.net.generate(x, max_new_tokens, temperature, top_k, eos_id=eos,
                                 repetition_penalty=repetition_penalty)[0, len(prompt):].tolist()
    ended = bool(out and out[-1] == eos)
    return tok.decode(out[:-1] if ended else out).decode("utf-8", errors="replace"), ended


def fit_context(tok, messages: list[dict], budget: int) -> tuple[list[dict], list[int]]:
    """Drop old user/assistant pairs until there is room for the next reply."""
    while True:
        prompt = chat_prompt(tok, messages)
        if len(prompt) <= budget:
            return messages, prompt
        if len(messages) == 1:
            raise ValueError("Message is too long for the available context. Shorten it or lower --max-new-tokens.")
        messages = messages[2:]


def run_chat(cfg: ChatConfig) -> None:
    if cfg.max_new_tokens < 1 or cfg.temperature < 0 or cfg.top_k < 0 or cfg.repetition_penalty < 1:
        raise SystemExit("Use a positive reply budget, nonnegative temperature and top-k, and a repetition penalty of at least 1.")
    path = cfg.ckpt / "checkpoints" / "last.ckpt" if cfg.ckpt.is_dir() else cfg.ckpt
    model = load_scoring_model(path, get_device())
    if cfg.max_new_tokens >= model.cfg.block_size:
        raise SystemExit("--max-new-tokens must be smaller than the model context.")
    if cfg.top_k > model.cfg.vocab_size:
        raise SystemExit("--top-k cannot exceed the vocabulary size.")
    tok = load_tokenizer(model.cfg)
    messages = []
    print(f"Chatting with {path}. :reset clears history; :quit exits.")
    try:
        while True:
            text = input("You: ").strip()
            if text == ":quit":
                break
            if text == ":reset":
                messages.clear()
                continue
            if not text:
                continue
            if any(marker in text for marker in SPECIALS):
                print("Messages cannot contain reserved chat markers.")
                continue
            try:
                messages, prompt = fit_context(tok, [*messages, {"role": "user", "content": text}],
                                               model.cfg.block_size - cfg.max_new_tokens)
            except ValueError as exc:
                print(exc)
                continue
            answer, _ = generate_reply(model, tok, prompt, cfg.max_new_tokens, temperature=cfg.temperature,
                                       top_k=cfg.top_k or None, repetition_penalty=cfg.repetition_penalty)
            answer = answer.partition(IM_START)[0].partition(EOT)[0].strip()
            print(f"Assistant: {answer}")
            messages.append({"role": "assistant", "content": answer})
    except (EOFError, KeyboardInterrupt):
        print()
