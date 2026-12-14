"""Draws the figures of `scaling-study.md` and prints the numbers behind its tables, from the local runs of the gpt project.

    uv run --group gpt projects/gpt/notes/figures.py      # PNGs into notes/assets/, markdown tables and fits on stdout

CPU only. Reads `<runs root>/gpt/<run>/{config.json, csv/metrics.csv, eval.json}` (eval.json is the latest full eval) and
counts parameters with the project's own `Config`. The run names below belong to the 2026-12-13 study, so a new study
needs new names. Light surface; ordered series (budgets, sizes) use the blue ramp, everything else one accent plus grey.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import tyro
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from zoo.paths import runs_root
from zoo.plot import plt

SIZES = (4, 6, 8, 10, 12)
FINAL = {  # annealed finals at 20 tokens/param
    4: "tpp-a64-l4-t20-b2048-x0.7",
    6: "lr-a64-l6-t20-b2048-x0.7",
    8: "lr-a64-l8-t20-b2048-x0.7",
    10: "lr-a64-l10-t20-b2048-x0.65-fp8",
    12: "lr-a64-l12-t20-b2048-x0.65-fp8",
}
TRUNK = {  # constant-LR trajectories at the tuned LR: to 32 tokens/param at L=4 and 6, to 16 above
    4: "tpp-a64-l4-t32-b2048-x0.7-trunk",
    6: "tpp-a64-l6-t32-b2048-x0.7-trunk",
    8: "lr-a64-l8-t16-b2048-x0.7-trunk",
    10: "lr-a64-l10-t16-b2048-x0.65-fp8-trunk",
    12: "lr-a64-l12-t16-b2048-x0.65-fp8-trunk",
}
COOLDOWNS = [  # (L, trunk at 0.8 D, final at D): the cooldown is the last 20% of the budget
    (4, "tpp-a64-l4-t4-b2048-x0.7-trunk", "tpp-a64-l4-t5-b2048-x0.7"),
    (4, "tpp-a64-l4-t8-b2048-x0.7-trunk", "tpp-a64-l4-t10-b2048-x0.7"),
    (4, "tpp-a64-l4-t16-b2048-x0.7-trunk", "tpp-a64-l4-t20-b2048-x0.7"),
    (4, "tpp-a64-l4-t32-b2048-x0.7-trunk", "tpp-a64-l4-t40-b2048-x0.7"),
    (6, "tpp-a64-l6-t4-b2048-x0.7-trunk", "tpp-a64-l6-t5-b2048-x0.7"),
    (6, "tpp-a64-l6-t8-b2048-x0.7-trunk", "tpp-a64-l6-t10-b2048-x0.7"),
    (6, "lr-a64-l6-t16-b2048-x0.7-trunk", "lr-a64-l6-t20-b2048-x0.7"),
    (6, "tpp-a64-l6-t32-b2048-x0.7-trunk", "tpp-a64-l6-t40-b2048-x0.7"),
    (8, "lr-a64-l8-t16-b2048-x0.7-trunk", "lr-a64-l8-t20-b2048-x0.7"),
    (10, "lr-a64-l10-t16-b2048-x0.65-fp8-trunk", "lr-a64-l10-t20-b2048-x0.65-fp8"),
    (12, "lr-a64-l12-t16-b2048-x0.65-fp8-trunk", "lr-a64-l12-t20-b2048-x0.65-fp8"),
]
MOE = {L: f"moe-a64-l{L}-e32k3s1-t20-b2048-x0.7" for L in (4, 6, 8)}  # MoE finals at 20 tokens/param: 32 experts, top-3 + 1 shared
MOE_E6 = {E: f"moe-a64-l6-e{E}k3s1-t20-b2048-x0.7" for E in (8, 16, 32, 64)}  # L=6 at 8-64 experts
MOE_L6 = [  # (cell, MoE run, dense final to compare with): the L=6 cells around the base one (32 experts, LR x0.7, balance weight 0.001)
    ("LR x0.5", "moe-a64-l6-e32k3s1-t20-b2048-x0.5", "lr-a64-l6-t20-b2048-x0.5"),
    ("base: 32 experts, LR x0.7", MOE[6], FINAL[6]),
    ("LR x1.0", "moe-a64-l6-e32k3s1-t20-b2048-x1.0", "lr-a64-l6-t20-b2048-x1.0"),
    ("8 experts", MOE_E6[8], FINAL[6]),
    ("16 experts", MOE_E6[16], FINAL[6]),
    ("64 experts", MOE_E6[64], FINAL[6]),
    ("balance weight 0.01", "moe-a64-l6-e32k3s1-t20-b2048-x0.7-aux0.01", FINAL[6]),
]
MOE_FINALS = list(dict.fromkeys([*MOE.values(), *(n for _, n, _ in MOE_L6)]))  # the nine MoE models of the study
SPEED_SKIP = {FINAL[4]}  # its steps/s is not comparable with the MoE run's (it did not have the GPU to itself)
BUDGETS = (6e16, 1e17, 2e17)  # FLOPs where the best size has a smaller and a larger neighbour among the trained sizes
POS = ["0-32", "32-64", "64-128", "128-256", "256-512", "512-1024", "1024-2048"]  # token positions in the window
TASKS = {  # eval task -> (name, metric)
    "wikitext": ("wikitext (bpb, lower is better)", "bpb"), "pg19": ("pg19 (bpb, lower is better)", "bpb"),
    "cbt_cn": ("CBT common nouns", "acc"), "lambada": ("LAMBADA", "acc"), "blimp": ("BLiMP", "acc"),
    "lama": ("LAMA", "acc"), "cbt_ne": ("CBT named entities", "acc"), "arc_easy": ("ARC-easy", "acc_norm"),
    "sciq": ("SciQ", "acc_norm"), "mmlu": ("MMLU", "acc"), "piqa": ("PIQA", "acc_norm"),
    "story_cloze": ("StoryCloze", "acc"), "hellaswag": ("HellaSwag", "acc_norm"),
    "arc_challenge": ("ARC-challenge", "acc_norm"), "copa": ("COPA", "acc"), "winogrande": ("WinoGrande", "acc"),
}

INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE = "#257de0"  # the series a chart is about
RAMP5 = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # blue 250/350/450/550/700: sizes L=4..12
RAMP3 = ["#84b9f3", "#257de0", "#0e3d7e"]  # blue 250/450/700: FLOPs budgets
PX, DPI = 0.75, 192  # points per CSS pixel; PNGs are drawn at 2x
MS, RING = 8.5, 2 * PX  # dot size in points (about 9 px of colour inside the ring) and the surface ring around it


@dataclass
class Figures:
    out: Path = Path(__file__).resolve().parent / "assets"  # where the PNGs go
    runs: Path = runs_root("gpt")  # run folders of the project
    tables: bool = True  # also print the markdown tables of the note


# ---------------------------------------------------------------- data


def load(root: Path) -> dict[str, dict]:
    """name -> run: config fields, validation curve [(step, tokens, loss, flops)], the full eval (None if unscored), median
    steps/s and, for a MoE run, the router's load imbalance ((busiest expert - mean) / mean, 0 = even)."""
    runs = {}
    for d in sorted(root.glob("*/")):
        try:
            blob = json.loads((d / "config.json").read_text())
            with (d / "csv" / "metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
        except FileNotFoundError:
            continue
        cfg = blob.get("config", blob)
        need = ("step", "val/tokens_seen", "val/loss", "val/flops")
        val = [tuple(float(r[k]) for k in need) for r in rows if all(r.get(k) for k in need)]
        if not val or cfg.get("block_size") != 2048:
            continue
        ev = json.loads((d / "eval.json").read_text()) if (d / "eval.json").exists() else None
        col = lambda k: [float(r[k]) for r in rows if r.get(k)]  # noqa: E731
        speed, imb = col("perf/steps_per_s"), col("train/moe_imbalance")
        mult = re.search(r"-x([0-9.]+?)(?:-|$)", cfg["name"])
        runs[cfg["name"]] = dict(
            name=cfg["name"], group=cfg.get("group"), L=cfg["n_layers"], cooldown=cfg.get("cooldown") or 0,
            fp8=cfg.get("fp8", "off"), mult=float(mult.group(1)) if mult else None, trunk=cfg["name"].endswith("-trunk"),
            val=[(s + 1, t, l, f) for s, t, l, f in val], ev=ev, loss=val[-1][2], steps=val[-1][0] + 1, cfg=cfg,
            moe=cfg.get("moe_experts") or 0, steps_per_s=float(np.median(speed)) if speed else None,
            imbalance=float(np.mean(imb[-50:])) if imb else None,  # router stats over the last 50 logged steps
        )
    return runs


def metric(run: dict, task: str, key: str, default=None):
    v = (((run["ev"] or {}).get("tasks") or {}).get(task) or {}).get(key)
    return default if v is None else v


def curve(run: dict) -> dict:
    v = np.array(run["val"])
    return dict(tokens=v[:, 1], loss=v[:, 2], flops=v[:, 3])


def at(c: dict, flops: float, key: str):
    """The trajectory's `key` at a FLOPs count, interpolated in log FLOPs; None outside the run."""
    if not c["flops"][0] <= flops <= c["flops"][-1]:
        return None
    return float(np.interp(np.log(flops), np.log(c["flops"]), c[key]))


def profiles(runs: dict) -> list[dict]:
    """Per FLOPs budget: [(tokens/param, loss above the best size, L)] and the optimum tokens/param interpolated with a
    parabola in log(params) through the best size and its two neighbours."""
    cur = {L: curve(runs[TRUNK[L]]) for L in SIZES}
    n = {L: runs[FINAL[L]]["ev"]["n_params"] for L in SIZES}
    out = []
    for C in BUDGETS:
        pts = [(at(cur[L], C, "tokens") / n[L], at(cur[L], C, "loss"), L) for L in SIZES if at(cur[L], C, "loss")]
        i = min(range(len(pts)), key=lambda k: pts[k][1])
        trio = [p[2] for p in pts[i - 1 : i + 2]]
        a, b, _ = np.polyfit(np.log([n[L] for L in trio]), [p[1] for p in pts[i - 1 : i + 2]], 2)
        n_opt = float(np.exp(-b / (2 * a)))
        fpt = np.polyfit(np.log([n[L] for L in trio]), np.log([cur[L]["flops"][-1] / cur[L]["tokens"][-1] for L in trio]), 1)
        opt = C / float(np.exp(np.polyval(fpt, np.log(n_opt)))) / n_opt
        best = pts[i][1]
        par = np.polyfit(np.log([p[0] for p in pts[i - 1 : i + 2]]), [p[1] - best for p in pts[i - 1 : i + 2]], 2)  # loss vs log(tokens/param)
        penalty = float(np.polyval(par, np.log(20)) - np.polyval(par, -par[1] / (2 * par[0])))  # 20 tokens/param vs the parabola's minimum
        out.append(dict(C=C, pts=[(t, l - best, L) for t, l, L in pts], opt=opt, best=best, penalty=penalty))
    return out


def lr_curve(runs: dict, L: int, trunk: bool) -> list[tuple[float, float]]:
    return sorted(
        (r["mult"], r["loss"]) for r in runs.values()
        if r["group"] == "lr" and r["L"] == L and r["trunk"] == trunk and r["mult"] and r["fp8"] == "off" and "-s1" not in r["name"]
    )


def cooldown_points(runs: dict) -> list[tuple[int, int, float]]:
    """(L, cooldown steps, net gain): trunk loss minus final loss, minus what the extra 25% of tokens alone would buy
    (the trunk's gain over its last doubling of tokens, times log2(1.25))."""
    rows = []
    for L, trunk, final in COOLDOWNS:
        a, b = runs[trunk], runs[final]
        v = np.array(a["val"])
        slope = float(np.interp(np.log(v[-1, 1] / 2), np.log(v[:, 1]), v[:, 2])) - v[-1, 2]
        rows.append((L, b["cooldown"], (a["loss"] - b["loss"]) - slope * np.log2(1.25)))
    return rows


@cache
def project_config():
    """The project's `Config` class, loaded by path (this script lives in a subfolder): it counts the parameters."""
    spec = importlib.util.spec_from_file_location("gpt_config", Path(__file__).resolve().parents[1] / "config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gpt_config"] = module  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module.Config


def params(run: dict) -> tuple[int, int]:
    """(all, active) parameters of a run's model: what the optimizer holds, and what one token uses."""
    cfg = project_config()(**run["cfg"])
    return cfg.n_params, cfg.n_params_active


def dense_equivalent(runs: dict, loss: float) -> tuple[float, float] | None:
    """The dense (parameters, training FLOPs) whose final loss equals `loss`, linear in log2 between the dense finals
    (same recipe, 20 tokens/param); None outside the ladder."""
    pts = sorted((runs[FINAL[L]]["loss"], np.log2(params(runs[FINAL[L]])[0]), np.log2(runs[FINAL[L]]["ev"]["flops"])) for L in SIZES)
    ys, xs, fs = (np.array(v) for v in zip(*pts))
    if not ys[0] <= loss <= ys[-1]:
        return None
    return float(2 ** np.interp(loss, ys, xs)), float(2 ** np.interp(loss, ys, fs))


# ---------------------------------------------------------------- drawing


def canvas(w: int, h: int, title: str, subtitle: str, cols: int = 1, left: int = 64, right: int = 24, top: int = 66,
           bottom: int = 52, gap: int = 56):
    """A w x h px figure: title, subtitle, then one row of `cols` axes."""
    fig = plt.figure(figsize=(w / 96, h / 96), dpi=DPI, facecolor=SURFACE)
    fig.text(24 / w, 1 - 18 / h, title, color=INK, fontsize=11.5, fontweight="bold", va="top")
    fig.text(24 / w, 1 - 40 / h, subtitle, color=MUTED, fontsize=8.8, va="top")
    pw = (w - left - right - gap * (cols - 1)) / cols
    axes = []
    for i in range(cols):
        ax = fig.add_axes([(left + i * (pw + gap)) / w, bottom / h, pw / w, (h - top - bottom) / h], facecolor=SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
            ax.spines[side].set_linewidth(1 * PX)
        ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
        ax.grid(axis="y", color=GRID, linewidth=1 * PX, linestyle="-")
        ax.set_axisbelow(True)
        axes.append(ax)
    return fig, axes


def ticks(axis, values, fmt) -> None:
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_locator(NullLocator())


def line(ax, xs, ys, color, marker="o", dots=True, **kw) -> None:
    ax.plot(xs, ys, "-", color=color, lw=2 * PX, solid_capstyle="round", solid_joinstyle="round", zorder=2, **kw)
    if dots:
        ax.plot(xs, ys, marker, color=color, ms=MS, mew=RING, mec=SURFACE, zorder=3)


def key(color, label, marker="o", linestyle="-") -> Line2D:
    return Line2D([0], [0], color=color, lw=2 * PX if linestyle else 0, ls=linestyle or "none", marker=marker, ms=MS,
                  mew=RING, mec=SURFACE, label=label)


def legend(target, handles, **kw):
    return target.legend(handles=handles, frameon=False, labelcolor=MUTED, fontsize=8.8, handlelength=2.2, **kw)


def reference(ax, x, text, y, ha="right") -> None:
    """Vertical reference line: 1.5 px, dashed 6 on / 4 off, secondary ink, ending in its name."""
    ax.axvline(x, color=MUTED, lw=1.5 * PX, dashes=(4.0, 2.67), zorder=1)
    ax.text(x * (0.95 if ha == "right" else 1.05), y, text, color=MUTED, fontsize=8.8, ha=ha, va="top")


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def fig_isoflop(runs: dict, out: Path) -> None:
    prof = profiles(runs)
    fig, (ax,) = canvas(880, 486, "Compute-optimal tokens per parameter",
                        "Val loss above the best model size at the same training FLOPs. Constant-LR runs at the tuned LR, no cooldown.\n"
                        "One line per FLOPs budget, one dot per size, the largest size at the left.", top=82)
    lo, hi = min(p["opt"] for p in prof), max(p["opt"] for p in prof)
    ax.axvspan(lo, hi, color=BLUE, alpha=0.10, lw=0)
    ax.text((lo * hi) ** 0.5, 0.215, f"interpolated optimum\n{lo:.1f}-{hi:.1f} tokens/param", color=MUTED, fontsize=8.8, ha="center", va="top")
    for i, (color, p) in enumerate(zip(RAMP3, prof)):  # points run from the smallest model (most tokens/param) to the largest
        xs, ys = [q[0] for q in p["pts"]], [q[1] for q in p["pts"]]
        line(ax, xs, ys, color)
        name = f"{p['C']:.0e}".replace("e+", "e") + (" FLOPs" if i == 0 else "")  # named beside the left end, where the lines are apart
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(11 if i == 0 else -11, 0), textcoords="offset points",
                    ha="left" if i == 0 else "right", va="center", color=MUTED, fontsize=8.8)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 45)
    ax.set_ylim(0, 0.25)
    ticks(ax.xaxis, [0.5, 1, 2, 4, 8, 16, 32], lambda v: f"{v:g}")
    ticks(ax.yaxis, [0, 0.05, 0.1, 0.15, 0.2, 0.25], lambda v: f"{v:.2f}")
    reference(ax, 20, "this study:\n20 tokens/param", 0.25)
    ax.set_xlabel("tokens per parameter", color=MUTED, fontsize=9, labelpad=8)
    ax.set_ylabel("val loss above the best size", color=MUTED, fontsize=9, labelpad=8)
    save(fig, out / "isoflop.png")


def fig_lr(runs: dict, out: Path) -> None:
    fig, axes = canvas(900, 490, "Pick the learning rate on the annealed loss",
                       "Val loss by LR multiplier (peak LR = 2e-3 x mult x 256/dim).\nAt L=8 the constant-LR trunk is flat over x0.35-0.7; the annealed final is not.",
                       cols=2, top=108, bottom=100, left=60, gap=44)
    for ax, L in zip(axes, (6, 8)):
        fin, trn = lr_curve(runs, L, False), lr_curve(runs, L, True)
        line(ax, *zip(*trn), MUTED)
        line(ax, *zip(*fin), BLUE)
        best = min(fin, key=lambda p: p[1])
        ax.annotate(f"{best[1]:.3f}", best, xytext=(0, -17), textcoords="offset points", ha="center", color=INK, fontsize=8.8)
        if L == 6:  # replicates of x0.5, drawn beside it so they do not hide behind the original dot
            for name, marker, dx in (("lr-a64-l6-t20-b2048-x0.5-s1", "D", 0.9), ("lr-a64-l6-t20-b2048-x0.5-fp8", "^", 1.1)):
                ax.plot([0.5 * dx], [runs[name]["loss"]], marker, color=BLUE, ms=MS - 1, mew=RING, mec=SURFACE, zorder=4)
        lo = np.floor((min(p[1] for p in fin) - 0.03) / 0.05) * 0.05
        ax.set_ylim(lo, lo + 0.22)
        ax.set_xscale("log")
        ax.set_xlim(0.2, 1.25)
        ticks(ax.xaxis, [0.25, 0.35, 0.5, 0.7, 1.0], lambda v: f"x{v:.2f}".rstrip("0") if v < 1 else "x1.0")
        ticks(ax.yaxis, list(np.round(np.arange(lo, lo + 0.2201, 0.05), 2)), lambda v: f"{v:.2f}")
        ax.set_title(f"L={L}  ({runs[FINAL[L]]['ev']['n_params'] / 1e6:.0f}M params)", color=INK, fontsize=9.5, loc="left", pad=10)
        ax.set_xlabel("LR multiplier", color=MUTED, fontsize=9, labelpad=8)
    axes[0].set_ylabel("val loss", color=MUTED, fontsize=9, labelpad=8)
    legend(fig, [key(BLUE, "annealed final, 20 tokens/param"), key(MUTED, "trunk, 16 tokens/param, constant LR"),
                 key(BLUE, "L=6 x0.5 replicate: bf16 seed 1 (shifted sideways)", "D", None),
                 key(BLUE, "L=6 x0.5 replicate: fp8 (shifted sideways)", "^", None)],
           loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, out / "lr.png")


def fig_cooldown(runs: dict, out: Path) -> tuple[float, float]:
    pts = cooldown_points(runs)
    steps = np.array([p[1] for p in pts], float)
    net = np.array([p[2] for p in pts])
    big = steps >= 2000
    slope, icpt = np.polyfit(np.log2(steps[big]), net[big], 1)
    fig, (ax,) = canvas(880, 460, "The cooldown pays by its length in steps, not by model size",
                        "Net val-loss gain from the 20% cooldown, with the gain the extra tokens alone would buy removed.\nDots are model sizes; the line is a fit on the cooldowns of 2,000 steps and up.",
                        top=82, left=84)
    ax.axhline(0, color=AXIS, lw=1 * PX, zorder=1)
    xs = np.array([2000, 31000.0])
    ax.plot(xs, icpt + slope * np.log2(xs), "-", color=INK, lw=2 * PX, solid_capstyle="round", zorder=2)
    for L, color in zip(SIZES, RAMP5):
        sel = [(s, g) for l, s, g in pts if l == L]
        ax.plot(*zip(*sel), "o", color=color, ms=MS, mew=RING, mec=SURFACE, zorder=3)
    breakeven = 2 ** (-icpt / slope)
    reference(ax, breakeven, f"break-even: {breakeven:,.0f} steps", 0.118, ha="left")
    ax.set_xscale("log", base=2)
    ax.set_xlim(400, 40000)
    ax.set_ylim(-0.03, 0.12)
    ticks(ax.xaxis, [500, 1000, 2000, 5000, 10000, 20000, 30000], lambda v: f"{v:,.0f}")
    ticks(ax.yaxis, [-0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12], lambda v: f"{v:+.2f}" if v else "0")
    ax.set_xlabel("cooldown steps", color=MUTED, fontsize=9, labelpad=8)
    ax.set_ylabel("net val-loss gain", color=MUTED, fontsize=9, labelpad=8)
    ax.text(31000, 0.046, f"fit: {slope:.3f} x log2(steps / {breakeven:,.0f})", color=MUTED, fontsize=8.8, ha="right", va="top")
    legend(ax, [key(c, f"L={L}", linestyle=None) for L, c in zip(SIZES, RAMP5)], loc="upper left", bbox_to_anchor=(0.0, 0.8), ncol=1)
    save(fig, out / "cooldown.png")
    return slope, breakeven


def fig_context(runs: dict, out: Path) -> None:
    pos = {L: [metric(runs[FINAL[L]], "val", "pos")[k]["bpb"] for k in POS] for L in SIZES}
    fig, axes = canvas(900, 460, "Scale helps equally at every position from 64 on",
                       "Val bits per byte by token position in the 2048 window (annealed finals).",
                       cols=2, top=92, bottom=88, left=60, gap=44)
    x = np.arange(len(POS))
    for L, color in zip(SIZES, RAMP5):
        line(axes[0], x, pos[L], color)
        if L > 4:
            line(axes[1], x, np.array(pos[L]) - np.array(pos[4]), color)
    axes[0].set_title("bpb", color=INK, fontsize=9.5, loc="left", pad=10)
    axes[1].set_title("bpb minus the L=4 model's (lower is better)", color=INK, fontsize=9.5, loc="left", pad=10)
    for ax in axes:
        ax.set_xlim(-0.4, len(POS) - 0.6)
        ticks(ax.xaxis, list(x), lambda v: POS[int(v)].replace("512-1024", "512-1k").replace("1024-2048", "1k-2k"))
        ax.set_xlabel("token position", color=MUTED, fontsize=9, labelpad=8)
    axes[0].set_ylim(0.9, 1.9)
    axes[1].set_ylim(-0.4, 0.0)
    ticks(axes[0].yaxis, [1.0, 1.2, 1.4, 1.6, 1.8], lambda v: f"{v:.1f}")
    ticks(axes[1].yaxis, [-0.4, -0.3, -0.2, -0.1, 0.0], lambda v: f"{v:+.1f}" if v else "0")
    legend(fig, [key(c, f"L={L}") for L, c in zip(SIZES, RAMP5)], loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    save(fig, out / "context.png")


def fig_moe(runs: dict, out: Path) -> None:
    dense = [(params(runs[FINAL[L]])[0] / 1e6, runs[FINAL[L]]["loss"]) for L in SIZES]
    moe = [(*(n / 1e6 for n in params(runs[MOE[L]])), runs[MOE[L]]["loss"]) for L in MOE]  # (all, active, loss)
    sweep = [(params(runs[MOE_E6[E]])[0] / 1e6, runs[MOE_E6[E]]["loss"], E) for E in MOE_E6]
    eq = dense_equivalent(runs, moe[-1][2])[0] / 1e6  # the dense size with the L=8 MoE's loss
    fig, axes = canvas(900, 500, "MoE is ahead per FLOP, behind per parameter",
                       "Val loss of the annealed finals, 20 tokens/param. MoE: 32 experts, top-3 + 1 shared, first layer dense.\n"
                       "Left: against the parameters a token uses (equal FLOPs to dense). Right: against all parameters.",
                       cols=2, top=100, bottom=98, left=60, gap=44)
    line(axes[1], [s[0] for s in sweep], [s[1] for s in sweep], RAMP5[0], dots=False)  # drawn first: the ladder's dots sit on it
    for ax, i in zip(axes, (1, 0)):  # x is the active (1) or the total (0) parameters of a MoE
        line(ax, *zip(*dense), MUTED)
        line(ax, [m[i] for m in moe], [m[2] for m in moe], BLUE)
        ax.plot(sorted([eq, moe[-1][i]]), [moe[-1][2]] * 2, color=MUTED, lw=1.5 * PX, dashes=(4.0, 2.67), zorder=1)
    for d, m in zip(dense, moe):  # equal-FLOPs pairs
        axes[0].plot([d[0], m[1]], [d[1], m[2]], "-", color=AXIS, lw=1 * PX, zorder=1)
    for n, loss, E in sweep:
        if E != 32:  # 32 is the ladder's L=6 point
            axes[1].plot([n], [loss], "D", color=RAMP5[0], ms=MS - 1, mew=RING, mec=SURFACE, zorder=3)
            axes[1].annotate(f"{E}", (n, loss), xytext=(0, 9), textcoords="offset points", ha="center", color=MUTED, fontsize=8.8)
        else:
            axes[1].annotate(f"{E}", (n, loss), xytext=(-9, -14), textcoords="offset points", ha="right", color=MUTED, fontsize=8.8)
    note = dict(color=MUTED, fontsize=8.8, ha="left", va="bottom")
    axes[0].text(0.03, 0.04, f"dashed: a dense model with the L=8 MoE's\nloss, {eq / moe[-1][1]:.1f}x its active parameters", transform=axes[0].transAxes, **note)
    axes[1].text(0.03, 0.04, f"dashed: a dense model with the L=8 MoE's\nloss; the MoE holds {moe[-1][0] / eq:.1f}x its parameters", transform=axes[1].transAxes, **note)
    axes[0].set_title("loss against active parameters", color=INK, fontsize=9.5, loc="left", pad=10)
    axes[1].set_title("loss against all parameters", color=INK, fontsize=9.5, loc="left", pad=10)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(6, 280)
        ax.set_ylim(2.75, 3.9)
        ticks(ax.xaxis, [8, 16, 32, 64, 128, 256], lambda v: f"{v:g}M")
        ticks(ax.yaxis, [2.8, 3.0, 3.2, 3.4, 3.6, 3.8], lambda v: f"{v:.1f}")
        ax.set_xlabel("parameters", color=MUTED, fontsize=9, labelpad=8)
    axes[0].set_ylabel("val loss", color=MUTED, fontsize=9, labelpad=8)
    legend(fig, [key(MUTED, "dense, L=4-12"), key(BLUE, "MoE, L=4-8"), key(RAMP5[0], "MoE at L=6 with 8, 16, 32, 64 experts (labelled)", "D")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig, out / "moe.png")


# ---------------------------------------------------------------- tables


def table_result(runs: dict) -> list[str]:
    out = ["| L | params | tokens | val loss (nats/token) | val bpb | gain per param doubling | gain per 10x FLOPs | LR mult |", "|---|---|---|---|---|---|---|---|"]
    prev = None
    for L in SIZES:
        r = runs[FINAL[L]]
        n, flops = r["ev"]["n_params"], r["ev"]["flops"]
        gains = ("", "") if prev is None else (f"{(prev[2] - r['loss']) / np.log2(n / prev[0]):.2f}", f"{(prev[2] - r['loss']) / np.log10(flops / prev[1]):.2f}")
        mult = f"{r['mult']:g}" + (", fp8" if r["fp8"] != "off" else "")
        out.append(f"| {L} | {n / 1e6:.1f}M | {r['ev']['tokens_seen'] / 1e9:.2f}B | {r['loss']:.3f} | {metric(r, 'val', 'bpb'):.3f} | {gains[0]} | {gains[1]} | {mult} |")
        prev = (n, flops, r["loss"])
    return out


def table_ladder(runs: dict) -> list[str]:
    def loss(name):
        return runs[name]["loss"] if name in runs else None

    out = ["| L | steps | constant x1.0 | cosine x1.0 | cooldown x1.0 | cooldown, tuned LR | constant minus tuned |", "|---|---|---|---|---|---|---|"]
    for L in (1, 2, 4, 6, 8):
        const, cos, wsd = loss(f"shapes-a64-l{L}-t20-b2048"), loss(f"anneal-a64-l{L}-t20-b2048"), loss(f"lr-a64-l{L}-t20-b2048-x1.0")
        tuned = loss(FINAL[L]) if L in FINAL else None
        steps = runs[f"shapes-a64-l{L}-t20-b2048"]["steps"]
        cells = [f"{v:.3f}" if v else "-" for v in (const, cos, wsd, tuned)]
        out.append(f"| {L} | {steps:,.0f} | " + " | ".join(cells) + f" | {const - tuned:.3f} |" if tuned else f"| {L} | {steps:,.0f} | " + " | ".join(cells) + " | - |")
    return out


def task_fits(runs: dict) -> tuple[dict, int]:
    """Per task, over the dense runs with a full eval and a val bpb under 1.45: the line score ~ val bpb as (coefficients,
    scatter sd around it, separation = score change over their bpb range / scatter), and the number of runs."""
    models = [r for r in runs.values() if not r["moe"] and metric(r, "val", "bpb") is not None and metric(r, "val", "bpb") < 1.45]
    x = np.array([metric(r, "val", "bpb") for r in models])
    fits = {}
    for task, (_, m) in TASKS.items():
        y = np.array([metric(r, task, m) for r in models], float)
        coef = np.polyfit(x, y, 1)
        sd = np.std(y - np.polyval(coef, x), ddof=2)
        fits[task] = (coef, sd, abs(coef[0]) * (x.max() - x.min()) / sd)
    return fits, len(models)


def table_downstream(runs: dict) -> list[str]:
    fin = {L: runs[FINAL[L]] for L in SIZES}
    fits, n = task_fits(runs)
    rows = []
    for task, (name, m) in TASKS.items():
        sep = fits[task][2]
        chance, se = metric(fin[12], task, "chance", 0.0), metric(fin[12], task, m + "_se")
        v = [metric(fin[L], task, m) for L in SIZES]
        cells = (f"{chance:.3f}", f"{(v[-1] - chance) / se:.1f}") if se else ("-", "-")  # losses have no chance level
        rows.append((sep, f"| {name} | {cells[0]} | " + " | ".join(f"{a:.3f}" for a in v) + f" | {cells[1]} | {sep:.0f} |"))
    out = [f"| task | chance | L=4 | L=6 | L=8 | L=10 | L=12 | z at L=12 | separation ({n} runs) |", "|---|---|---|---|---|---|---|---|---|"]
    return out + [r for _, r in sorted(rows, reverse=True)]


def table_moe(runs: dict) -> list[str]:
    out = ["| L | active / all params | dense val loss | MoE val loss | gain | dense-equivalent size | gain per active-param doubling, dense / MoE | steps/s dense → MoE (time per step) |", "|---|---|---|---|---|---|---|---|"]
    prev = None
    for L, name in MOE.items():
        d, m = runs[FINAL[L]], runs[name]
        total, active = params(m)
        eq = dense_equivalent(runs, m["loss"])
        eq_cell = f"{eq[0] / 1e6:.1f}M ({eq[0] / active:.2f}x params, {eq[1] / m['ev']['flops']:.1f}x FLOPs)" if eq else "-"
        gains = "" if prev is None else f"{(prev[0] - d['loss']) / np.log2(active / prev[2]):.2f} / {(prev[1] - m['loss']) / np.log2(active / prev[2]):.2f}"
        speed = "-" if d["name"] in SPEED_SKIP else f"{d['steps_per_s']:.1f} → {m['steps_per_s']:.1f} (x{d['steps_per_s'] / m['steps_per_s']:.2f})"
        out.append(f"| {L} | {active / 1e6:.1f}M / {total / 1e6:.1f}M | {d['loss']:.3f} | {m['loss']:.3f} | {d['loss'] - m['loss']:+.3f} | {eq_cell} | {gains} | {speed} |")
        prev = (d["loss"], m["loss"], active)
    return out


def table_moe_cells(runs: dict) -> list[str]:
    d = runs[FINAL[6]]
    out = ["| L=6 cell | val loss | gain over dense (same LR) | all params | steps/s | router imbalance |", "|---|---|---|---|---|---|",
           f"| dense, LR x0.7 | {d['loss']:.3f} | - | {params(d)[0] / 1e6:.1f}M | {d['steps_per_s']:.1f} | - |"]
    for label, name, dense in MOE_L6:
        r = runs[name]
        out.append(f"| {label} | {r['loss']:.3f} | {runs[dense]['loss'] - r['loss']:+.3f} | {params(r)[0] / 1e6:.1f}M | {r['steps_per_s']:.1f} | {r['imbalance']:.2f} |")
    return out


def table_moe_downstream(runs: dict) -> list[str]:
    """MoE against dense on the tasks that separate the dense runs (separation >= 10). The first columns read positive = MoE
    ahead (bits per byte flipped). "At equal val bpb": the models' distance from the dense score-vs-bpb line in scatter sds of
    that line, averaged over L=4, 6, 8 (0 = scores like a dense model of equal val bpb; the dense finals show how far the
    line itself is off at these sizes)."""
    fits, _ = task_fits(runs)
    out = ["| task | L=4 | L=6 | L=8 | dense L=4 → 8 | at equal val bpb, in sd: MoE | dense |", "|---|---|---|---|---|---|---|"]
    stray = []  # (MoE distance in sd, task, MoE models below the line, dense finals below it)
    for task in sorted(TASKS, key=lambda t: -fits[t][2]):
        coef, sd, sep = fits[task]
        if sep < 10:
            continue
        name, m = TASKS[task]
        sign = -1 if m == "bpb" else 1
        resid = lambda r: sign * (metric(r, task, m) - np.polyval(coef, metric(r, "val", "bpb")))  # noqa: E731
        cells = []
        for L in MOE:
            d, o = runs[FINAL[L]], runs[MOE[L]]
            delta = sign * (metric(o, task, m) - metric(d, task, m))
            se = [metric(r, task, m + "_se") for r in (d, o)]
            cells.append(f"{delta:+.3f}" + ("*" if all(se) and abs(delta) > 2 * np.hypot(*se) else ""))  # * = over 2 se, the two models unpaired
        gain = sign * (metric(runs[FINAL[8]], task, m) - metric(runs[FINAL[4]], task, m))
        far = [round(np.mean([resid(runs[n]) for n in names]) / sd, 1) + 0.0 for names in (MOE.values(), [FINAL[L] for L in MOE])]  # + 0.0: no "-0.0"
        stray.append((far[0], name, sum(resid(runs[n]) < 0 for n in MOE_FINALS), sum(resid(runs[FINAL[L]]) < 0 for L in SIZES)))
        out.append(f"| {name.replace(', lower is better', '')} | " + " | ".join(cells) + f" | {gain:+.3f} | {far[0]:+.1f} | {far[1]:+.1f} |")
    far, name, below_moe, below_dense = min(stray)
    left = [t for t in TASKS if fits[t][2] < 10]
    worst = max(abs(metric(runs[MOE[L]], t, TASKS[t][1]) - metric(runs[FINAL[L]], t, TASKS[t][1])) / np.hypot(*(metric(runs[n], t, TASKS[t][1] + "_se") for n in (MOE[L], FINAL[L])))
                for t in left for L in MOE)
    return out + ["", f"furthest below the dense line: {name} ({far:+.1f} sd): {below_moe} of {len(MOE_FINALS)} MoE models are below it, {below_dense} of {len(SIZES)} dense finals",
                  f"left out (separation < 10): {', '.join(TASKS[t][0] for t in left)}; their largest MoE-dense difference is {worst:.1f} se (unpaired)"]


def main(cfg: Figures) -> None:
    runs = load(cfg.runs)
    cfg.out.mkdir(parents=True, exist_ok=True)
    fig_isoflop(runs, cfg.out)
    fig_lr(runs, cfg.out)
    slope, breakeven = fig_cooldown(runs, cfg.out)
    fig_context(runs, cfg.out)
    fig_moe(runs, cfg.out)
    if cfg.tables:
        print(f"\ncooldown fit: net gain = {slope:.4f} x log2(steps / {breakeven:,.0f})")
        prof = profiles(runs)
        print("optimum tokens/param by budget: " + ", ".join(f"{p['C']:.0e}: {p['opt']:.1f}" for p in prof))
        print("loss penalty of 20 tokens/param by budget: " + ", ".join(f"{p['C']:.0e}: {p['penalty']:.3f}" for p in prof))
        slope = np.polyfit(np.log10([p["C"] for p in prof]), [p["best"] for p in prof], 1)[0]
        print(f"best loss falls {-slope:.3f} per 10x FLOPs over these budgets, so the penalty is worth x{10 ** (np.mean([p['penalty'] for p in prof]) / -slope):.2f} compute")
        for title, lines in (("result", table_result(runs)), ("ladder", table_ladder(runs)), ("downstream", table_downstream(runs)),
                             ("moe", table_moe(runs)), ("moe cells", table_moe_cells(runs)),
                             ("moe downstream", table_moe_downstream(runs))):
            print(f"\n## {title}\n" + "\n".join(lines))


if __name__ == "__main__":
    main(tyro.cli(Figures))
