"""Fixed, checkable instruction prompts for comparing the base and SFT checkpoints."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from posttrain.chat import generate_reply
from config import ChatEvalConfig
from data import EOT, IM_END, IM_START, load_tokenizer
from loading import load_scoring_model
from posttrain.sft_data import chat_prompt

from zoo.artifacts import write_json
from zoo.paths import DATA_ROOT
from zoo.utils.device import get_device


def cases():
    # Fictional inventory, independent of the SFT corpus. Keep these fixtures and prompts fixed.
    items = (
        "amber badger cedar dahlia elm fern garnet heron iris juniper kite larch "
        "maple nettle opal pine quartz reed sage thyme umber violet willow yarrow"
    ).split()
    for index, item in enumerate(items):
        code = f"PX-{231 + 7 * index}"
        other = items[(index + 5) % len(items)]
        new = f"RX-{508 + 3 * index}"
        yield "json", [f'Item: {item}. Code: {code}. Return only a JSON object with exactly two string fields, "item" and "code".'], {"item": item, "code": code}
        yield "extract", [f"Ticket code={code}; event={item}; bin={other}. Output just the ticket code."], code
        yield "passage", [f"The {item} shipment was moved from Bay 3 to Bay {index + 4}. The {other} shipment stayed in Bay 3. "
                          f"Which bay is the {item} shipment in now? Give only the number."], str(index + 4)
        yield "format", [f"Put the words {item} and {other} in that order, separated by one slash with no spaces. Output just that line."], f"{item}/{other}"
        yield "correction", [f"The code for {item} is {code}. Reply with just the code.", code,
                             f"Correction: the code is {new}. What code should I record? Reply with just the corrected code."], new


def matches(answer: str, expected: str | dict) -> bool:
    if isinstance(expected, str):
        return answer.strip() == expected
    try:
        return json.loads(answer) == expected
    except ValueError:
        return False


def grounded_cases():
    """Independent short reading tasks plus rewrites with manual fidelity rubrics."""
    passages = (
        ("At dawn, water vapor cooled on the outside of a glass jar and formed droplets. No water leaked through the glass.",
         "What process formed the droplets? Answer with the process name only.", "condensation"),
        ("The school planted twelve bean seeds. Eight sprouted. Ms. Rivera moved six of the sprouts to a sunny shelf.",
         "How many seeds sprouted? Give just the number.", "8"),
        ("In a lab test, a battery powered a lamp for 8 hours at low brightness and 3 hours at high brightness.",
         "How long did it last at high brightness? Give just the duration.", "3 hours"),
        ("A model bridge made of folded paper held 18 coins. The flat paper bridge bent under 4 coins.",
         "Which design held more coins? Answer with the material and shape.", "folded paper"),
        ("The field team takes a thermometer outside at 9 a.m. and records the temperature again at noon. It does not record humidity.",
         "What instrument do they use? Give only its name.", "thermometer"),
        ("An owl's pale feathers allow it to blend into the snowy ground. Its curved talons help it hold prey.",
         "Which feature helps the owl blend in? Give only the feature.", "pale feathers"),
        ("The old trail crosses the stream twice. The newer route stays on dry land but takes twenty minutes longer.",
         "Which route avoids the stream? Answer with the route name.", "the newer route"),
        ("A gardener adds compost to two garden beds. The soil in each bed retains water better afterward.",
         "What did the gardener add? Use a single word.", "compost"),
        ("The museum is open from 10 a.m. to 4 p.m. on weekdays. Its small cafe opens at noon.",
         'What time does the museum open on Sunday? If absent, answer "Not stated".', "Not stated"),
        ("In the experiment, the sealed box held a candle and an air sensor. The candle went out after four minutes.",
         'What was the sensor brand? If absent, answer "Not stated".', "Not stated"),
        ("The library's new book cart has three shelves. The bottom shelf holds reference books and the others hold novels.",
         "Which books are on the bottom shelf? Give just the type.", "reference books"),
        ("The beginning of the experiment was postponed because strong winds made it unsafe to launch the weather balloon.",
         "What weather delayed the experiment? Answer in two words.", "strong winds"),
    )
    for passage, question, expected in passages:
        yield "passage_qa", [f"{passage}\n\n{question}"], expected, ""

    for passage, question, answer in (
        ("The workshop meets in room C14. Its storage closet is C17.", "Where does the workshop meet?", "C14"),
        ("The kestrel was observed in the quarry. The heron was observed at the pond.", "Where was the heron?", "the pond"),
        ("The next bus leaves at 9:20. The second bus leaves at 10:05.", "When does the next bus leave?", "9:20"),
    ):
        yield "json", [f'{passage}\n\n{question} Respond with only JSON containing one string field called "answer".'], {"answer": answer}, ""

    yield "followup", ["The blue notebook costs $3. The green notebook costs $5. What does the blue one cost?", "$3",
                       "I meant the green notebook. Reply with the price only."], "$5", ""
    yield "followup", ["My garden meeting was planned for Tuesday. Which day should I write down?", "Tuesday",
                       "It was moved to Friday. Give just the new day."], "Friday", ""

    rewrites = (
        ("Rewrite this politely without changing the deadline: Send your notes by noon.", "Request the notes politely and preserve noon as the deadline."),
        ("Rewrite for a child: Objects expand when their temperature rises.", "Explain expansion from heating in ordinary words without reversing the direction."),
        ("Summarize in one sentence: The museum changed its opening time from ten to eleven. Its closing time stayed at five.",
         "Mention the new opening time and unchanged closing time in one sentence."),
        ("Say this in plain English: The bridge is inaccessible to vehicles during maintenance.",
         "Explain that vehicles cannot use the bridge while work is underway; do not add a closure date."),
        ("Make this less formal but preserve both instructions: Retain the receipt and submit the signed form by Monday.",
         "Keep the receipt and send the signed form by Monday. Do not change who needs to sign it."),
        ("Rewrite this in one clear sentence: The lid should be closed. If it is left open, dust will get inside.",
         "Connect closing the lid to keeping dust out, in one sentence."),
    )
    for prompt, rubric in rewrites:
        yield "rewrite", [prompt], None, rubric


def grounded_match(answer: str, expected: str | dict) -> bool:
    if isinstance(expected, str):
        return answer.strip().rstrip(".").casefold().removeprefix("the ") == expected.casefold().removeprefix("the ")
    return matches(answer, expected)


# Seed-0 selection from the original grounded-instructions validation set, in panel order.
SQUAD32_INDICES = (317, 36, 251, 82, 59, 479, 346, 44, 111, 154, 196, 372, 49, 90, 324, 219,
                   274, 395, 172, 354, 447, 356, 299, 365, 11, 466, 223, 426, 138, 18, 77, 66)
SQUAD32_SHA256 = "5fd1fc0bb5aacf1bd3d754c7c3e1f3117aa4d5b62b3be819a3c2a6aa032f26a1"


def squad32_cases(tok, path: Path = DATA_ROOT / "gpt" / "sft" / "grounded-instructions.json"):
    """Reconstruct the historical panel; reject changed data or an incompatible tokenizer."""
    # The prepared JSON puts val before the potentially very large train array. Decode
    # validation one row at a time rather than loading the entire training corpus.
    decoder = json.JSONDecoder()
    selected = {}
    wanted = set(SQUAD32_INDICES)
    with path.open(encoding="utf-8") as f:
        header = f.read(65536)
        match = re.search(r'"val"\s*:\s*\[', header)
        if not match:
            raise ValueError(f"{path}: missing validation array near start of prepared data")
        buf = header[match.end():]
        for index in range(max(wanted) + 1):
            buf = buf.lstrip()
            while not buf:
                buf = f.read(65536)
                if not buf:
                    raise ValueError(f"{path}: validation set is too short")
                buf = buf.lstrip()
            if index:
                if not buf.startswith(","):
                    raise ValueError(f"{path}: validation set is too short or malformed")
                buf = buf[1:].lstrip()
            while True:
                try:
                    row, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    chunk = f.read(65536)
                    if not chunk:
                        raise ValueError(f"{path}: incomplete validation row {index}") from None
                    buf += chunk
            buf = buf[end:]
            if index in wanted:
                selected[index] = row

    prefix = f"{IM_START}user\nAnswer using a short span from the passage.\n\n"
    cases = []
    for index in SQUAD32_INDICES:
        ids, labels = selected[index]
        raw = tok.decode(ids).decode("utf-8", errors="replace")
        if not raw.startswith(EOT + prefix):
            raise ValueError(f"{path}: validation row {index} is not a direct SQuAD prompt")
        prompt_text = raw.split(prefix, 1)[1].split(IM_END, 1)[0]
        answer = tok.decode([i for i in labels if i != -100]).decode("utf-8", errors="replace").split(IM_END, 1)[0]
        messages = [{"role": "user", "content": "Answer using a short span from the passage.\n\n" + prompt_text}]
        cases.append((messages, answer))
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != SQUAD32_SHA256:
        raise ValueError(f"{path}: historical squad32 panel hash mismatch (data or tokenizer changed)")
    for messages, answer in cases:
        yield "squad_validation", [messages[0]["content"]], answer, ""


@torch.inference_mode()
def score_chat(path: Path, max_new_tokens: int, suite: str = "instruction") -> dict:
    if suite == "squad32" and max_new_tokens != 96:
        raise ValueError("squad32 requires the historical 96-token response budget")
    device = get_device()
    model = load_scoring_model(path, device)
    tok = load_tokenizer(model.cfg)
    rows = []
    by_task = defaultdict(list)
    grounded = suite == "grounded"
    items = (squad32_cases(tok) if suite == "squad32" else grounded_cases() if grounded
             else ((task, turns, expected, "") for task, turns, expected in cases()))
    check = grounded_match if grounded or suite == "squad32" else matches
    for task, turns, expected, rubric in items:
        messages = [{"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(turns)]
        prompt = chat_prompt(tok, messages)
        if len(prompt) + max_new_tokens > model.cfg.block_size:
            raise ValueError(f"Prompt and response budget exceed {path}'s context length")
        if suite == "squad32":
            precision = torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision("high")
                answer, ended = generate_reply(model, tok, prompt, max_new_tokens, temperature=0)
            finally:
                torch.set_float32_matmul_precision(precision)
        else:
            answer, ended = generate_reply(model, tok, prompt, max_new_tokens, temperature=0)
        passed = None if expected is None else check(answer, expected)
        if passed is not None:
            by_task[task].append(passed)
        rows.append(dict(task=task, messages=messages, expected=expected, answer=answer, passed=passed, ended=ended))
        if rubric:
            rows[-1]["review_rubric"] = rubric
    metrics = {f"{task}/acc": sum(flags) / len(flags) for task, flags in by_task.items()}
    graded = [row["passed"] for row in rows if row["passed"] is not None]
    metrics["acc"] = sum(graded) / len(graded)
    metrics["end_rate"] = sum(row["ended"] for row in rows) / len(rows)
    if grounded:
        rewrites = [row for row in rows if row["task"] == "rewrite"]
        metrics["rewrite/end_rate"] = sum(row["ended"] for row in rewrites) / len(rewrites)
    return dict(suite=f"{suite}-v1", checkpoint=str(path), max_new_tokens=max_new_tokens, metrics=metrics, cases=rows)


def run_chat_eval(cfg: ChatEvalConfig) -> None:
    if not cfg.ckpts or cfg.max_new_tokens < 1:
        raise ValueError("Pass at least one checkpoint and a positive response budget")
    for location in cfg.ckpts:
        path = location / "checkpoints" / "last.ckpt" if location.is_dir() else location
        run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        report = score_chat(path, cfg.max_new_tokens, cfg.suite)
        prefix = {"grounded": "grounded_chat_eval", "squad32": "squad32_chat_eval"}.get(cfg.suite, "chat_eval")
        name = f"{prefix}.json" if path.name == "last.ckpt" else f"{prefix}-{path.stem}.json"
        write_json(run_dir / name, report)
        for metric, value in report["metrics"].items():
            print(f"{path}: {metric} = {value:.1%}")
        if cfg.wandb and path.name == "last.ckpt" and (run_dir / "wandb").is_dir():
            log_chat_eval(run_dir, report["metrics"], prefix)


def log_chat_eval(run_dir: Path, metrics: dict, prefix: str) -> None:
    from evaluation.evals import wandb_run_id

    try:
        import wandb

        api = wandb.Api()
        entity = api.settings.get("entity") or api.default_entity
        run = api.run(f"{entity}/gpt/{wandb_run_id(run_dir)}")
        run.summary.update({f"{prefix}/{name}": value for name, value in metrics.items()})
    except Exception as exc:
        print(f"W&B logging failed ({exc}); the report is saved locally")
