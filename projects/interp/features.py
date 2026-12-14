"""What does each CLT feature respond to? Runs a trained CLT over held-out windows and records, per feature:

- `freq`, `mean_act`, `max_act`: how often it fires (fraction of tokens) and how strongly (in the CLT's scaled units);
- `examples`: its top activations, at most one per window, as `left` context, `token`, `right` context, `act`, `window`, `pos`;
- `promotes` / `suppresses`: the output tokens its decoder pushes up and down, through the final norm weight and the unembedding
  (the direct path only: a feature that mostly feeds later layers has a weak direct effect).

Writes `features.json` and `summary.txt` to `<run dir>/features/` (or `--out`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import gigatoken as gt
import torch
from data import FixedWindows, corpus_dir
from module import LitCLT


@dataclass
class FeaturesConfig:
    """Dump what every feature of a trained CLT responds to (inference only; reads held-out validation windows)."""

    ckpt: str = ""  # a clt run's checkpoint, e.g. runs/interp/<run id>/checkpoints/<best>.ckpt (run from the repo root)
    windows: int = 2000  # held-out windows to scan (block_size tokens each)
    batch_size: int = 32  # windows per forward pass
    layers: tuple[int, ...] = ()  # layers to dump (default: all)
    examples: int = 6  # top examples kept per feature
    context: int = 14  # tokens of left context in an example
    sample: int = 6  # random live features per layer printed in summary.txt
    out: str = ""  # output directory (default: <run dir>/features)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def run(cfg: FeaturesConfig) -> None:
    dev = pick_device()
    module = LitCLT.load_from_checkpoint(cfg.ckpt, map_location="cpu").to(dev).eval()
    module.lm.to(dev)
    clt, lm = module.clt, module.lm
    n_layers, n_feat, block = clt.n_layers, clt.n_latents, module.cfg.block_size
    layers = cfg.layers or tuple(range(n_layers))
    root = corpus_dir(module.gpt_cfg)
    ds, tok = FixedWindows(root / "validation", block, cfg.windows), gt.Tokenizer(root / "tokenizer.json")
    n_tokens, e = len(ds) * block, cfg.examples

    def decode(ids) -> str:
        return tok.decode([int(i) for i in ids]).decode("utf-8", errors="replace").replace("\n", "⏎")

    count = {l: torch.zeros(n_feat, device=dev) for l in layers}
    total = {l: torch.zeros(n_feat, device=dev) for l in layers}
    best_v = {l: torch.full((n_feat, e), -1.0, device=dev) for l in layers}  # top activation per feature, one per window
    best_w = {l: torch.zeros(n_feat, e, dtype=torch.long, device=dev) for l in layers}
    best_p = {l: torch.zeros(n_feat, e, dtype=torch.long, device=dev) for l in layers}

    with torch.no_grad():
        for b0 in range(0, len(ds), cfg.batch_size):
            ids = range(b0, min(b0 + cfg.batch_size, len(ds)))
            w = torch.stack([ds[i] for i in ids]).to(dev)
            ins, _ = module.activations(w[:, :-1])
            for l in layers:
                vals, top = clt.encode(ins[l] / clt.in_scale[l], l)
                z = clt.dense(vals, top, n_feat)  # (B*T, F), zero except the k active features
                count[l] += (z > 0).sum(0)
                total[l] += z.sum(0)
                mv, mp = z.view(len(ids), block, n_feat).max(1)  # per window: the feature's strongest token
                win = torch.arange(b0, b0 + len(ids), device=dev).expand(n_feat, -1)
                v, sel = torch.cat([best_v[l], mv.T], 1).topk(e, dim=1)
                best_w[l] = torch.cat([best_w[l], win], 1).gather(1, sel)
                best_p[l] = torch.cat([best_p[l], mp.T], 1).gather(1, sel)
                best_v[l] = v

        emb = lm.tok_emb.weight if lm.lm_head is None else lm.lm_head.weight
        out: dict = {"meta": {"ckpt": cfg.ckpt, "windows": len(ds), "tokens": n_tokens, "n_latents": n_feat, "k": clt.k}, "layers": {}}
        lines: list[str] = []
        gen = torch.Generator().manual_seed(0)
        for l in layers:
            freq = (count[l] / n_tokens).cpu()
            live = (freq > 0).nonzero().flatten().tolist()
            # the feature's total write to the residual stream: its decoder rows, un-standardised, summed over the layers it feeds
            write = (clt.W_dec[l] * clt.out_scale[l:][None, :, None]).sum(1)
            logit = (write * lm.norm.weight) @ emb.T
            up, down = logit.topk(8, dim=1).indices.cpu(), (-logit).topk(8, dim=1).indices.cpu()
            feats = {}
            for f in live:
                ex = []
                for v, wi, p in zip(best_v[l][f].tolist(), best_w[l][f].tolist(), best_p[l][f].tolist()):
                    if v <= 0:
                        continue
                    t = ds[wi].tolist()
                    ex.append({"left": decode(t[max(0, p - cfg.context) : p]), "token": decode(t[p : p + 1]), "right": decode(t[p + 1 : p + 5]), "act": round(v, 3), "window": wi, "pos": p})
                feats[str(f)] = {"freq": float(freq[f]), "mean_act": float(total[l][f] / count[l][f]), "max_act": float(best_v[l][f].max()), "examples": ex,
                                 "promotes": [decode([i]) for i in up[f].tolist()], "suppresses": [decode([i]) for i in down[f].tolist()]}
            out["layers"][str(l)] = feats
            q = torch.quantile(freq[live], torch.tensor([0.1, 0.5, 0.9, 1.0])).tolist() if live else [0] * 4
            lines += [f"=== layer {l}: {len(live)}/{n_feat} features fire ({n_feat - len(live)} dead on these windows); freq p10 {q[0]:.4f} p50 {q[1]:.4f} p90 {q[2]:.4f} max {q[3]:.3f};"
                      f" dense (>10% of tokens): {int((freq > 0.1).sum())}"]
            for f in [live[i] for i in torch.randperm(len(live), generator=gen)[: cfg.sample].tolist()]:
                d = feats[str(f)]
                lines.append(f"  feature {f}  freq {d['freq']:.4f}  max {d['max_act']:.2f}  promotes: {' | '.join(d['promotes'][:5])}  suppresses: {' | '.join(d['suppresses'][:3])}")
                lines += [f"    {x['left']}[[{x['token']}]]{x['right']}   ({x['act']:.2f})" for x in d["examples"][:3]]

    out_dir = Path(cfg.out) if cfg.out else Path(cfg.ckpt).parent.parent / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "features.json").write_text(json.dumps(out))
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_dir}/features.json and summary.txt")
