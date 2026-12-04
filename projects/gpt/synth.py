"""Synthetic evaluation sets, built from a corpus's validation split without a model or hand labels. Every item has an exact
answer and a covariate (distance, length or relation), so accuracy can be plotted against it.

  synth_kv          three people, each with a value (colour, town, pet or food); filler of a measured number of tokens; then a
                    question about one of them. The three candidate values have equal token counts. Chance 1/3. By distance.
  synth_copy        L random token ids (never words: no multi-token spellings), then the first k of them again. The next token is
                    the answer; three others from the sequence are the distractors. Chance 1/4. By L.
  synth_repetition  a sentence after an unrelated control sentence, and after 1..5 copies of itself: the gain from the copies,
                    in bits per token. It measures copying, which a good model does well; looping is synth_loop's business.
  synth_loop        32 validation prompts of 64 tokens, and 128 greedy tokens after each: how much the model repeats itself
                    (repeated 4-grams, distinct bigrams, the share of continuations whose last 32 tokens occurred earlier).
  synth_fact        twenty common facts, four candidates of equal token count: a sanity floor (LAMA is the factual test).
  synth_lambada     the last word of a passage whose previous occurrence is at most MAX_PASSAGE_TOKENS back. A fixed trigram model
                    of the training data does not predict it from the last sentence, and its word pair does not repeat within the
                    passage. By distance to the previous occurrence, in words (approximate).

Each set is a JSONL file, shuffled so that any prefix is a random sample. manifest.json holds each file's SHA-256: the
evaluation refuses a set that has changed since `synth` wrote it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LN2 = math.log(2)
COPIES = 5  # repetition: the sentence after an unrelated control sentence (0 copies), then after 1..COPIES copies of itself
LM_TOKENS = 20_000_000  # lambada: training tokens the local trigram model counts (all 500M would not fit in the memory of a laptop)
KV_DISTANCES = (0, 256, 512, 1024, 1536)  # kv_recall: filler tokens, nominal (each item stores what it measured)
COPY_LENGTHS = (32, 64, 128, 256, 512)  # copy: tokens in the random sequence
MAX_PASSAGE_TOKENS = 1500  # lambada: a passage holds at most this many tokens, so a previous occurrence is at most this far back
LOCAL_MAX_P = 0.02  # lambada: the target's geometric-mean probability under the local trigram model must be at most this
LOOP_PROMPTS, LOOP_PROMPT_TOKENS, LOOP_NEW_TOKENS = 32, 64, 128  # loop: prompts, prompt tokens, greedy tokens generated
FACT_ITEMS = 20
LAMBADA_BUCKETS = ((0, 30, "lt30"), (30, 100, "30to99"), (100, 300, "100to299"), (300, 1 << 60, "300plus"))  # words to the previous occurrence

NAMES = ["Mara", "Tomas", "Elena", "Jonas", "Priya", "Hugo", "Nadia", "Felix", "Ingrid", "Omar", "Lucia", "Anton", "Sana", "Viktor", "Mina", "Rafael", "Greta", "Dev", "Alma", "Bruno"]
ATTRIBUTES = {  # attribute -> (fact with {n} and {v}, question with {n}, values)
    "colour": ("{n}'s favourite colour is{v}.", "{n}'s favourite colour is", ["teal", "crimson", "amber", "violet", "olive", "scarlet", "indigo", "ivory", "navy", "coral", "lilac", "mustard"]),
    "town": ("{n} grew up in{v}.", "{n} grew up in", ["Lisbon", "Oslo", "Cairo", "Lima", "Hanoi", "Zagreb", "Perth", "Quito", "Porto", "Bergen", "Turin", "Kyoto", "Mombasa", "Leeds"]),
    "pet": ("{n} has a pet{v}.", "{n} has a pet", ["parrot", "gecko", "rabbit", "ferret", "tortoise", "hamster", "spaniel", "canary", "beagle", "iguana", "goldfish", "poodle"]),
    "food": ("{n}'s favourite food is{v}.", "{n}'s favourite food is", ["ramen", "lasagne", "falafel", "paella", "risotto", "dumplings", "pancakes", "curry", "tacos", "gnocchi", "pierogi", "bibimbap"]),
}
FACTS = {  # relation -> (prompt with {x}, [(subject, answer with its leading space)])
    "capital": ("The capital of {x} is", [("France", " Paris"), ("Italy", " Rome"), ("Spain", " Madrid"), ("Germany", " Berlin"), ("Japan", " Tokyo"),
                                          ("Egypt", " Cairo"), ("Canada", " Ottawa"), ("Australia", " Canberra"), ("Brazil", " Brasilia"), ("Russia", " Moscow"),
                                          ("Greece", " Athens"), ("Portugal", " Lisbon"), ("Norway", " Oslo"), ("Sweden", " Stockholm"), ("Poland", " Warsaw"),
                                          ("Turkey", " Ankara"), ("Kenya", " Nairobi"), ("Peru", " Lima"), ("Cuba", " Havana"), ("Austria", " Vienna"),
                                          ("Ireland", " Dublin"), ("Finland", " Helsinki"), ("Argentina", " Buenos Aires"), ("Thailand", " Bangkok")]),
    "symbol": ("The chemical symbol for {x} is", [("gold", " Au"), ("silver", " Ag"), ("iron", " Fe"), ("lead", " Pb"), ("copper", " Cu"), ("sodium", " Na"),
                                                  ("potassium", " K"), ("tin", " Sn"), ("mercury", " Hg"), ("oxygen", " O"), ("hydrogen", " H"), ("carbon", " C"),
                                                  ("nitrogen", " N"), ("helium", " He"), ("calcium", " Ca"), ("zinc", " Zn"), ("neon", " Ne"), ("chlorine", " Cl"),
                                                  ("sulfur", " S"), ("magnesium", " Mg"), ("aluminium", " Al"), ("phosphorus", " P")]),
    "young": ("A baby {x} is called", [("cat", " a kitten"), ("dog", " a puppy"), ("owl", " an owlet"), ("duck", " a duckling"), ("bear", " a cub"),
                                       ("deer", " a fawn"), ("cow", " a calf"), ("sheep", " a lamb"), ("horse", " a foal"), ("goat", " a kid"),
                                       ("frog", " a tadpole"), ("swan", " a cygnet"), ("kangaroo", " a joey"), ("goose", " a gosling"), ("pig", " a piglet"),
                                       ("rabbit", " a kit")]),
}
STOP = {"the", "and", "that", "this", "with", "from", "have", "were", "they", "their", "there", "which", "would", "about", "into", "than", "then", "them", "these", "those", "what", "when", "will", "your"}
WORD = re.compile(r"[A-Za-z']+")
JUNK = re.compile(r"[|<>\[\]{}*#\\@]|https?:|www\.|Image Credit")


# --- text --------------------------------------------------------------------------------------------------------------


def is_prose(s: str) -> bool:
    """A sentence of running text: 5 to 80 words, capitalised, ending in . ! or ?, with no markup and few digits."""
    if not 5 <= len(s.split()) <= 80 or s[-1:] not in (".", "!", "?"):
        return False
    if s[0] not in "\"'" and not s[0].isupper():
        return False
    return not JUNK.search(s) and sum(c.isdigit() for c in s) <= 0.1 * len(s)


def word_key(w: str) -> str:
    """A word as the name it may be: lower case, without quotes and a possessive 's (Mara's, 'Dev')."""
    return re.sub(r"('s|')$", "", w.lower()).strip("'")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]


def documents(ids, eot: int, tok) -> list[str]:
    """The documents of a token stream (split at end-of-text), as text."""
    ids = np.asarray(ids)
    docs, start = [], 0
    for e in np.flatnonzero(ids == eot):
        if e - start > 1:
            docs.append(tok.decode(ids[start:e].tolist()).decode("utf-8", errors="replace"))
        start = e + 1
    return docs


def prose_by_doc(docs: list[str], tok) -> list[list[tuple[str, int]]]:
    """The prose sentences of each document, with their token counts. Other sentences are dropped, so two prose sentences can
    be neighbours across a dropped one."""
    return [[(s, len(list(tok.encode(s)))) for s in sentences(d) if is_prose(s)] for d in docs]


def distance_bucket(words: int) -> str:
    for lo, hi, name in LAMBADA_BUCKETS:
        if lo <= words < hi:
            return name
    raise AssertionError(words)


def fits(block_size: int, prompt_len: int, cand_lens: list[int]) -> bool:
    """Whether the prompt, its end-of-text token and the longest candidate fit one window."""
    return bool(cand_lens) and all(cand_lens) and 1 + prompt_len + max(cand_lens) <= block_size


def equal_groups(pool: list[str], tok, k: int = 3) -> list[list[str]]:
    """The values of a pool that share a token count (as candidates, with their leading space), in groups of at least k."""
    groups = defaultdict(list)
    for v in pool:
        groups[len(list(tok.encode(" " + v)))].append(v)
    return [g for g in groups.values() if len(g) >= k]


# --- a local baseline for lambada --------------------------------------------------------------------------------------


class LocalLM:
    """A stupid-backoff trigram model (Brants et al., 2007) of a fixed slice of the training tokens: the local baseline. A word
    it predicts well from the two tokens before it is local, whatever the rest of the passage says."""

    BACKOFF = 0.4

    def __init__(self, tokens, vocab: int) -> None:
        t = np.asarray(tokens, dtype=np.int64)
        self.V, self.n = vocab, len(t)
        self.uni = np.bincount(t, minlength=vocab).astype(np.float64)
        self.bi_keys, self.bi_counts = np.unique(t[:-1] * vocab + t[1:], return_counts=True)
        self.tri_keys, self.tri_counts = np.unique((t[:-2] * vocab + t[1:-1]) * vocab + t[2:], return_counts=True)

    @staticmethod
    def _count(keys: np.ndarray, counts: np.ndarray, key: int) -> float:
        i = int(np.searchsorted(keys, key))
        return float(counts[i]) if i < len(keys) and int(keys[i]) == key else 0.0

    def prob(self, a: int, b: int, c: int) -> float:
        a, b, c, V = int(a), int(b), int(c), self.V  # Python ints: numpy's fixed-width ones overflow in the keys
        t = self._count(self.tri_keys, self.tri_counts, (a * V + b) * V + c)
        if t:
            return t / self._count(self.bi_keys, self.bi_counts, a * V + b)
        bc = self._count(self.bi_keys, self.bi_counts, b * V + c)
        if bc:
            return self.BACKOFF * bc / self.uni[b]
        return max(self.BACKOFF**2 * self.uni[c] / self.n, 1e-12)

    def word_prob(self, context: list[int], target: list[int]) -> float:
        """The geometric-mean probability of the target's tokens, each predicted from the two tokens before it."""
        ctx = list(context[-2:])
        logs = 0.0
        for c in target:
            logs += math.log(self.prob(ctx[-2], ctx[-1], c))
            ctx.append(c)
        return math.exp(logs / len(target))


# --- the sets ----------------------------------------------------------------------------------------------------------


def filler_text(prose: list[tuple[str, int]], tok, rng, target: int, banned: set[str]) -> tuple[str, int]:
    """Consecutive prose sentences from a random place, skipping any with a banned word, up to `target` tokens (never over).
    Returns the text and its measured token count."""
    if target <= 0:
        return "", 0
    start = int(rng.integers(len(prose)))
    picked, total = [], 0
    for step in range(min(5000, 4 * len(prose))):
        s, k = prose[(start + step) % len(prose)]
        if banned & {word_key(w) for w in WORD.findall(s)}:
            continue
        if total + k > target:
            break
        picked.append(s)
        total += k + 1
    text = " ".join(picked)
    return text, (len(list(tok.encode(text))) if text else 0)


def kv_items(prose, tok, rng, n: int, block_size: int, distances: tuple[int, ...] = KV_DISTANCES) -> list[dict]:
    pools = {a: equal_groups(ATTRIBUTES[a][2], tok) for a in ATTRIBUTES}
    attrs = [a for a in ATTRIBUTES if pools[a]]
    per = n // len(distances)
    out = []
    for d in distances:
        made = tries = 0
        while made < per and tries < 50 * per:
            tries += 1
            attr = attrs[int(rng.integers(len(attrs)))]
            fact, query, _ = ATTRIBUTES[attr]
            group = pools[attr][int(rng.integers(len(pools[attr])))]
            vals = [group[j] for j in rng.permutation(len(group))[:3]]
            names = [NAMES[j] for j in rng.permutation(len(NAMES))[:3]]
            gold = int(rng.integers(3))
            filler, filler_tokens = filler_text(prose, tok, rng, d, {w.lower() for w in names + vals})
            if not d - 96 <= filler_tokens <= d:  # the bucket is the nominal distance d; the measured filler lies at most 96 tokens under it
                continue
            head = " ".join(fact.format(n=names[i], v=" " + vals[i]) for i in range(3))
            prompt = head + ("\n\n" + filler if filler else "") + "\n\n" + query.format(n=names[gold])
            cands = [" " + v for v in vals]
            prompt_len = len(list(tok.encode(prompt)))
            if not fits(block_size, prompt_len, [len(list(tok.encode(c))) for c in cands]):
                continue
            out.append({"task": "synth_kv", "prompt": prompt, "candidates": cands, "gold": gold,
                        "meta": {"bucket": f"d{d}", "distance_tokens": filler_tokens, "prompt_tokens": prompt_len, "attribute": attr}})
            made += 1
    return out


def copy_items(vocab_ids: np.ndarray, rng, n: int, block_size: int, lengths: tuple[int, ...] = COPY_LENGTHS) -> list[dict]:
    per = n // len(lengths)
    out = []
    for L in lengths:
        for _ in range(per):
            seq = [int(x) for x in rng.choice(vocab_ids, size=L, replace=False)]
            k = int(rng.integers(1, L))  # the repeat shows seq[:k]; the answer is seq[k]
            answer = seq[k]
            others = [x for x in seq if x != answer]
            cands = [answer] + [others[j] for j in rng.permutation(len(others))[:3]]
            order = [int(x) for x in rng.permutation(4)]
            prompt = seq + seq[:k]
            if not fits(block_size, len(prompt), [1]):
                continue
            out.append({"task": "synth_copy", "prompt_ids": prompt, "candidate_ids": [[cands[j]] for j in order], "gold": order.index(0),
                        "meta": {"bucket": f"L{L}", "length": L, "shown": k}})
    return out


def repetition_items(prose, rng, n: int) -> list[dict]:
    pool = [s for s, _ in prose if 10 <= len(s.split()) <= 30]
    out = []
    for j in rng.permutation(len(pool))[:n]:
        s = pool[int(j)]
        c = pool[int(rng.integers(len(pool)))]
        while c == s and len(pool) > 1:
            c = pool[int(rng.integers(len(pool)))]
        out.append({"task": "synth_repetition", "sentence": s, "control": c, "meta": {}})
    return out


def loop_items(val_ids: np.ndarray, rng, n: int) -> list[dict]:
    starts = rng.integers(0, len(val_ids) - LOOP_PROMPT_TOKENS, size=n)
    return [{"task": "synth_loop", "prompt_ids": val_ids[int(s) : int(s) + LOOP_PROMPT_TOKENS].tolist(), "meta": {}} for s in starts]


def fact_items(tok, rng, n: int, block_size: int) -> list[dict]:
    groups = {}
    for rel, (_, pairs) in FACTS.items():
        by_len = defaultdict(list)
        for pair in pairs:
            by_len[len(list(tok.encode(pair[1])))].append(pair)
        groups[rel] = [g for g in by_len.values() if len(g) >= 4]
    rels = [r for r in FACTS if groups[r]]
    out, used, tries = [], set(), 0
    while len(out) < n and tries < 100 * n:
        tries += 1
        rel = rels[len(out) % len(rels)]
        group = groups[rel][int(rng.integers(len(groups[rel])))]
        g = int(rng.integers(len(group)))
        subj, ans = group[g]
        if (rel, subj) in used:
            continue
        others = [group[j][1] for j in range(len(group)) if j != g]
        cands = [ans] + [others[j] for j in rng.permutation(len(others))[:3]]
        order = [int(x) for x in rng.permutation(4)]
        prompt = FACTS[rel][0].format(x=subj)
        if not fits(block_size, len(list(tok.encode(prompt))), [len(list(tok.encode(c))) for c in cands]):
            continue
        used.add((rel, subj))
        out.append({"task": "synth_fact", "prompt": prompt, "candidates": [cands[j] for j in order], "gold": order.index(0),
                    "meta": {"bucket": rel, "relation": rel}})
    return out


def lambada_items(docs: list[list[tuple[str, int]]], tok, lm: LocalLM, rng, block_size: int, per_bucket: int) -> tuple[list[dict], dict[str, int]]:
    """Passages whose last word occurred earlier in the passage: not a stop word, at least four letters, not in the last sentence,
    its word pair not repeated in the passage, and improbable under the local trigram model given the last sentence alone.
    Returns the items (stratified by distance, `per_bucket` each where there are enough) and the count available per bucket."""
    found = defaultdict(list)
    for di, doc in enumerate(docs):
        if len(doc) < 3:
            continue
        texts = [s for s, _ in doc]
        prefix = [0]
        for _, k in doc:
            prefix.append(prefix[-1] + k)
        words = [[w.lower() for w in WORD.findall(s)] for s in texts]
        last_word: dict[str, int] = {}
        last_pair: dict[tuple[str, str], int] = {}
        lo = 0
        for j, s in enumerate(texts):
            core = s[:-1].rstrip()
            m = re.search(r"([A-Za-z']+)$", core)
            if m and j >= 1:
                target, head = m.group(1), core[: m.start()].rstrip()
                head_words = [w.lower() for w in WORD.findall(head)]
                t = target.lower()
                while prefix[j + 1] - prefix[lo] > MAX_PASSAGE_TOKENS:
                    lo += 1
                if (head_words and target.isalpha() and len(target) >= 4 and t not in STOP and t not in head_words and t not in words[j - 1]
                        and t in last_word and last_word[t] >= lo and last_pair.get((head_words[-1], t), -1) < lo):
                    start = int(rng.integers(lo, last_word[t] + 1))
                    dist = sum(len(words[i]) for i in range(last_word[t] + 1, j)) + len(head_words) + 1
                    local = [int(x) for x in np.asarray(tok.encode(texts[j - 1] + " " + head)).tolist()][-2:]
                    target_ids = [int(x) for x in np.asarray(tok.encode(" " + target)).tolist()]
                    if len(local) == 2 and target_ids:
                        p = lm.word_prob(local, target_ids)
                        if p <= LOCAL_MAX_P:
                            found[distance_bucket(dist)].append((di, start, j, head, target, p, dist))
            for w in words[j]:
                last_word[w] = j
            for a, b in zip(words[j], words[j][1:], strict=False):  # the adjacent pairs: the tail is one shorter
                last_pair[(a, b)] = j
    out, available = [], {}
    for _, _, name in LAMBADA_BUCKETS:
        cands = found.get(name, [])
        available[name] = len(cands)
        taken = 0
        for idx in rng.permutation(len(cands)):
            if taken >= per_bucket:
                break
            di, start, j, head, target, p, dist = cands[int(idx)]
            prompt = " ".join(s for s, _ in docs[di][start:j]) + " " + head
            prompt_len = len(list(tok.encode(prompt)))
            if not fits(block_size, prompt_len, [len(list(tok.encode(" " + target)))]):
                continue
            out.append({"task": "synth_lambada", "prompt": prompt, "candidates": [" " + target], "gold": 0,
                        "meta": {"bucket": name, "distance_words": dist, "local_p": round(p, 5), "prompt_tokens": prompt_len}})
            taken += 1
    return out, available


def repetition_stats(ids: list[int]) -> tuple[float, float]:
    """The share of repeated 4-grams and the share of distinct bigrams of a generated token sequence (0 and 1 when too short)."""
    g4 = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    g2 = [tuple(ids[i : i + 2]) for i in range(len(ids) - 1)]
    rep4 = 1 - len(set(g4)) / len(g4) if g4 else 0.0
    distinct2 = len(set(g2)) / len(g2) if g2 else 1.0
    return rep4, distinct2


def looped(ids: list[int], span: int = 32) -> bool:
    """Whether the last `span` tokens of a continuation already occurred, whole, earlier in it: the model has gone round a cycle."""
    tail = ids[-span:]
    return any(ids[i : i + span] == tail for i in range(len(ids) - 2 * span + 1))


def build(*, docs: list[str], val_ids: np.ndarray, train_ids: np.ndarray, tok, meta: dict, n: int, seed: int, block_size: int,
          dataset: str, tokenizer: Path) -> tuple[dict[str, list[dict]], dict]:
    prose_docs = [d for d in prose_by_doc(docs, tok) if d]
    prose = [p for d in prose_docs for p in d]
    lm = LocalLM(train_ids, meta["vocab_size"])
    specials = set(meta["special_tokens"].values())
    vocab_ids = np.array([i for i in range(meta["vocab_size"]) if i not in specials])
    def stream(k: int) -> np.random.Generator:  # one stream per set, so that each set is reproducible on its own
        return np.random.default_rng([seed, k])

    per_lambada = n // len(LAMBADA_BUCKETS)
    lambada, available = lambada_items(prose_docs, tok, lm, stream(6), block_size, per_lambada)
    built = {
        "synth_kv": kv_items(prose, tok, stream(1), n, block_size),
        "synth_copy": copy_items(vocab_ids, stream(2), n, block_size),
        "synth_repetition": repetition_items(prose, stream(3), n),
        "synth_loop": loop_items(val_ids, stream(4), LOOP_PROMPTS),
        "synth_fact": fact_items(tok, stream(5), FACT_ITEMS, block_size),
        "synth_lambada": lambada,
    }
    requested = {"synth_kv": n, "synth_copy": n, "synth_repetition": n, "synth_loop": LOOP_PROMPTS, "synth_fact": FACT_ITEMS,
                 "synth_lambada": per_lambada * len(LAMBADA_BUCKETS)}
    manifest = {
        "version": 2, "dataset": dataset, "seed": seed, "block_size": block_size,
        "tokenizer_sha256": hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest(),
        "local_max_p": LOCAL_MAX_P, "max_passage_tokens": MAX_PASSAGE_TOKENS, "lm_train_tokens": len(train_ids),
        "copies": COPIES, "loop_new_tokens": LOOP_NEW_TOKENS, "sets": {},
    }
    sets = {}
    for i, (name, items) in enumerate(built.items()):
        order = np.random.default_rng([seed, 7, i]).permutation(len(items))  # shuffled, so that any prefix is a random sample
        sets[name] = [items[int(j)] for j in order]
        manifest["sets"][name] = {"requested": requested[name], "items": len(items),
                                  "buckets": dict(Counter(it["meta"].get("bucket", "all") for it in items))}
    manifest["sets"]["synth_lambada"]["available"] = available
    return sets, manifest


def write(root: Path, sets: dict[str, list[dict]], manifest: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, items in sets.items():
        data = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items).encode()
        (root / f"{name}.jsonl").write_bytes(data)
        manifest["sets"][name].update({"file": f"{name}.jsonl", "sha256": hashlib.sha256(data).hexdigest()})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def read(root: Path, task: str, hint: str) -> tuple[list[dict], str]:
    """The items of one set, after checking their SHA-256 against the manifest. Returns the items and the digest."""
    path = root / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{root} has no synthetic sets: run `{hint}` first")
    entry = json.loads(path.read_text())["sets"].get(task)
    if entry is None or "sha256" not in entry:
        raise SystemExit(f"{task} is not in {path}: run `{hint}` again")
    data = (root / entry["file"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["sha256"]:
        raise SystemExit(f"{root / entry['file']} changed since `synth` wrote it: run `{hint}` again")
    return [json.loads(line) for line in data.decode().split("\n") if line], digest


def show(name: str, items: list[dict], k: int) -> None:
    print(f"\n{'=' * 90}\n{name}: {len(items)} items\n{'=' * 90}")
    for i, it in enumerate(items[:k]):
        print(f"--- #{i} {json.dumps(it.get('meta', {}))}")
        if "sentence" in it:
            print(f"  sentence: {it['sentence']}\n  control:  {it['control']}")
        elif "prompt_ids" in it:
            print(f"  prompt ids ({len(it['prompt_ids'])}): {it['prompt_ids'][:20]} ...")
            if "candidate_ids" in it:
                print(f"  candidates: {it['candidate_ids']}  gold: {it['gold']}")
        else:
            p = it["prompt"]
            shown = p if len(p) <= 700 else p[:300] + f" [ ... {len(p) - 600:,} characters ... ] " + p[-300:]
            print("  prompt: " + shown.replace("\n", "\\n"))
            print(f"  candidates: {it['candidates']}  gold: {it['candidates'][it['gold']]}")
