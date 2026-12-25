"""The project's W&B saved views, built with wandb-workspaces: `uv run --group gpt projects/gpt/cli.py workspace`.

The views live on W&B and this file is their source: run the command again after changing it and the views are rebuilt in
place (their URLs are kept in `<runs>/gpt/workspaces.json`; `--new` makes fresh ones). Hand edits in the UI are overwritten.
Pretraining views show only the 2,048-token-block runs (the older 256-token study stays out of the way).

  training  loss, optimisation and throughput curves of every run, against steps and FLOPs
  evals     the full evaluation suite (`eval/<task>/<metric>`, 230 values a run) of the 20-tokens-per-parameter models:
            scaling in parameters and FLOPs, per-model bars, bits per byte by context position, a parallel-coordinates overview
  lr        the learning-rate sweep: final loss and bits per byte against the peak LR, one colour per model size
  tokens    the token budget: final loss against tokens per parameter at the working LR, one colour per model size
  moe       MoE against dense at equal active size: final loss against active and total parameters, the cooldown curves, the L=6 sweeps (LR, experts, balance weight), router balance
  sft       assistant loss and instruction evaluation, including reader diagnostics
  grpo      reader policy optimization, mixed-group search and learning

A run's `eval/...` numbers are in its summary (one history row at its last step), so the panels read them as summary metrics.
"""

import json

from config import WorkspaceConfig

from zoo.paths import runs_root

try:
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws
except ImportError as e:  # only the gpt dependency group has it
    raise SystemExit("the workspace command needs wandb-workspaces: run it as `uv run --group gpt projects/gpt/cli.py workspace`") from e

PROJECT = "gpt"
STEP = "trainer/global_step"
BLOCK = ws.Config("block_size") == 2048
GROUP = ws.Metric("Group")  # the run's group is a run property: ws.Config("group") would filter on a config key `Group`, which no run has, and the view would show nothing
WORKING_LR = (ws.Config("lr") >= 0.00135, ws.Config("lr") <= 0.00145)  # x0.7 of the 2e-3 reference: the multiplier the token-budget sweep ran at


def ev(task: str, metric: str) -> wr.SummaryMetric:
    return wr.SummaryMetric(f"eval/{task}/{metric}")


def grid(panels: list, cols: int = 3, w: int = 8, h: int = 6) -> list:
    """Lays the panels out left to right, `cols` to a row."""
    for i, p in enumerate(panels):
        p.layout = wr.Layout(x=w * (i % cols), y=h * (i // cols), w=w, h=h)
    return panels


def curve(title: str, *y: str, x: str = STEP, log_x: bool = False, log_y: bool = False, smooth: float = 0.0) -> wr.LinePlot:
    return wr.LinePlot(
        title=title, x=x, y=list(y), log_x=log_x or None, log_y=log_y or None, ignore_outliers=True, max_runs_to_show=100,  # W&B draws only 10 runs unless told
        smoothing_type="exponential" if smooth else None, smoothing_factor=smooth or None,
    )


def scatter(title: str, x, y, z=None, log_x: bool = False, log_y: bool = False) -> wr.ScatterPlot:
    return wr.ScatterPlot(title=title, x=x, y=y, z=z, log_x=log_x or None, log_y=log_y or None)


def note(text: str) -> ws.Section:
    return ws.Section(name="About", is_open=True, panels=grid([wr.MarkdownPanel(markdown=text)], cols=1, w=24, h=5))


def training() -> tuple[list[ws.Section], list]:
    sections = [
        note("**Training curves** of every 2,048-block run. x is the optimizer step (16,384 tokens each) unless the title says FLOPs. "
             "Losses are the EMA weights' on the held-out split. Built by `projects/gpt/cli.py workspace`; edit that, not this view."),
        ws.Section(name="Loss", is_open=True, panels=grid([
            curve("train loss", "train/loss", log_y=True, smooth=0.9),
            curve("val loss", "val/loss", log_y=True),
            curve("val bits per byte", "val/bpb", log_y=True),
            curve("val loss against FLOPs", "val/loss", x="val/flops", log_x=True, log_y=True),
            curve("val bits per byte against FLOPs", "val/bpb", x="val/flops", log_x=True, log_y=True),
        ])),
        ws.Section(name="Optimisation", panels=grid([
            curve("learning rate", "lr-AdamW/pg1", "lr-AdamW/pg2"),
            curve("gradient norm", "stats/grad_norm", "stats/grad_norm_max", log_y=True, smooth=0.6),
            curve("update / weight ratio", "stats/update_ratio", log_y=True, smooth=0.6),
            curve("weight norm", "stats/weight_norm"),
            curve("gradient cosine (successive steps)", "stats/grad_cos", smooth=0.6),
        ])),
        ws.Section(name="Throughput", panels=grid([curve("steps per second", "perf/steps_per_s", smooth=0.6)])),
    ]
    return sections, [BLOCK]


def evals() -> tuple[list[ws.Section], list]:
    size = wr.Config("n_params")
    by_size = [(t, m) for t, m in (("val", "bpb"), ("wikitext", "bpb"), ("pg19", "bpb"), ("blimp", "acc"), ("hellaswag", "acc_norm"), ("piqa", "acc_norm"),
                                    ("lambada", "acc"), ("arc_easy", "acc_norm"), ("winogrande", "acc"))]
    scaling = [scatter(f"{t} {m} against parameters", size, ev(t, m), log_x=True, log_y=m == "bpb") for t, m in by_size]
    scaling.append(scatter("val bits per byte against training FLOPs", wr.SummaryMetric("train/flops"), ev("val", "bpb"), log_x=True, log_y=True))
    buckets = ["0-32", "32-64", "64-128", "128-256", "256-512", "512-1024", "1024-2048"]
    sections = [
        note("**Full evaluation suite** (`cli.py eval`, no `--quick`) of the models trained to 20 tokens per parameter, 2,048-token blocks: the cosine and shapes ladders, "
             "the learning-rate bracket cells, the fp8 and seed repeats and the L=10/12 runs. The constant-LR trunks are left out (different recipe). "
             "Values are `eval/<task>/<metric>`: bits per byte for the loss sets (lower is better), accuracy for the rest. Built by `projects/gpt/cli.py workspace`."),
        ws.Section(name="Scaling", is_open=True, panels=grid(scaling)),
        ws.Section(name="Per model", panels=grid([
            wr.BarPlot(title="bits per byte", metrics=[ev("val", "bpb"), ev("wikitext", "bpb"), ev("pg19", "bpb")], orientation="h", max_runs_to_show=60),
            wr.BarPlot(title="accuracy", metrics=[ev(t, m) for t, m in (("blimp", "acc"), ("hellaswag", "acc_norm"), ("piqa", "acc_norm"), ("sciq", "acc_norm"), ("arc_easy", "acc_norm"),
                                                                       ("lambada", "acc"), ("winogrande", "acc"), ("copa", "acc"), ("story_cloze", "acc"))], orientation="h", max_runs_to_show=60),
        ], cols=2, w=12, h=9)),
        ws.Section(name="Context position", panels=grid([
            wr.BarPlot(title="val bits per byte by position in the window (mean over runs of a size)", metrics=[ev("val", f"pos/{b}/bpb") for b in buckets],
                       orientation="v", groupby=wr.Config("n_layers"), groupby_aggfunc="mean"),
        ], cols=1, w=24, h=7)),
        ws.Section(name="Overview", panels=grid([
            wr.ParallelCoordinatesPlot(title="size and scores", columns=[
                wr.ParallelCoordinatesPlotColumn(metric=wr.Config("n_layers")), wr.ParallelCoordinatesPlotColumn(metric=ev("val", "bpb")),
                wr.ParallelCoordinatesPlotColumn(metric=ev("wikitext", "bpb")), wr.ParallelCoordinatesPlotColumn(metric=ev("blimp", "acc")),
                wr.ParallelCoordinatesPlotColumn(metric=ev("hellaswag", "acc_norm")), wr.ParallelCoordinatesPlotColumn(metric=ev("lambada", "acc")),
            ]),
        ], cols=1, w=24, h=8)),
    ]
    return sections, [BLOCK, ws.Config("tokens_per_param") == 20]


def lr() -> tuple[list[ws.Section], list]:
    peak, layers = wr.Config("lr"), wr.Config("n_layers")
    sections = [
        note("**Learning-rate sweep**: models trained to 20 tokens per parameter (a constant-LR trunk to 16, then a 20% linear cooldown), group `lr`. x is the peak LR "
             "(`--lr`, the multiplier x 2e-3 at the reference width, scaled by (256/dim)^lr_width_exp), colour is the number of layers. The fp8 and seed-1 repeats of L=6 x0.5 sit on "
             "the same x as their bf16 run, so they show the noise. Built by `projects/gpt/cli.py workspace`."),
        ws.Section(name="Final loss against peak LR", is_open=True, panels=grid([
            scatter("val loss", peak, wr.SummaryMetric("val/loss"), z=layers, log_x=True),
            scatter("val bits per byte (full eval)", peak, ev("val", "bpb"), z=layers, log_x=True),
            scatter("blimp accuracy (full eval)", peak, ev("blimp", "acc"), z=layers, log_x=True),
        ])),
    ]
    return sections, [BLOCK, GROUP == "lr", ws.Config("tokens_per_param") == 20]


def tokens() -> tuple[list[ws.Section], list]:
    budget, layers = wr.Config("tokens_per_param"), wr.Config("n_layers")
    sections = [
        note("**Token budget**: final (annealed) loss against tokens per parameter at the working LR (x0.7), groups `tpp` and `lr`; colour is the number of layers. "
             "The constant-LR trunks of each cell are left out. Built by `projects/gpt/cli.py workspace`."),
        ws.Section(name="Final loss against tokens per parameter", is_open=True, panels=grid([
            scatter("val loss", budget, wr.SummaryMetric("val/loss"), z=layers, log_x=True, log_y=True),
            scatter("val bits per byte (full eval)", budget, ev("val", "bpb"), z=layers, log_x=True, log_y=True),
            scatter("val loss against training FLOPs", wr.SummaryMetric("train/flops"), wr.SummaryMetric("val/loss"), z=layers, log_x=True, log_y=True),
        ])),
    ]
    return sections, [BLOCK, GROUP.isin(["tpp", "lr"]), ws.Config("tokens_per_param").isin([5, 10, 20, 40]), *WORKING_LR]


def moe() -> tuple[list[ws.Section], list]:
    active, total, experts, layers = wr.Config("n_params_active"), wr.Config("n_params"), wr.Config("moe_experts"), wr.Config("n_layers")
    final, shade = wr.SummaryMetric("val/loss"), [wr.GradientPoint("#8a8f98", 0), wr.GradientPoint("#6baed6", 4), wr.GradientPoint("#08306b", 100)]  # grey = dense, then blue, darker for more experts

    def dots(title: str, x, y, z=experts, **kw) -> wr.ScatterPlot:
        p = scatter(title, x, y, z, **kw)
        if z is experts:
            p.gradient = shade
        return p

    scores = [("val", "bpb"), ("wikitext", "bpb"), ("pg19", "bpb"), ("blimp", "acc"), ("hellaswag", "acc_norm"), ("lambada", "acc")]
    sections = [
        note("**MoE against dense at equal active size.** MoE (group `moe`): after the first layer every MLP is 1 shared + E routed experts, top 3, each 1/4 of a dense MLP wide, so active parameters and FLOPs per token "
             "match the dense model of the same layers and width (within 0.5%); steps, tokens, data order and recipe are the same. Dense: the 20-tokens-per-parameter ladder at its working LR (groups `tpp`, `lr`) and the L=6 LR bracket. "
             "Only the annealed runs are shown (the constant-LR trunks are left out), so curves start where the cooldown branches off. Colour is the number of routed experts, grey is dense. "
             "steps/s depends on what else shared the GPU. Evals appear once a run's full `cli.py eval` has run. Built by `projects/gpt/cli.py workspace`."),
        ws.Section(name="Final loss", is_open=True, panels=grid([
            dots("val loss against active parameters", active, final, log_x=True, log_y=True),
            dots("val loss against total parameters", total, final, log_x=True, log_y=True),
        ], cols=2, w=12, h=9)),
        ws.Section(name="Curves", is_open=True, panels=grid([curve("val loss", "val/loss", log_y=True), curve("train loss", "train/loss", log_y=True, smooth=0.9)], cols=2, w=12, h=8)),
        ws.Section(name="Sweeps (L=6)", is_open=True, panels=grid([
            dots("val loss against peak LR", wr.Config("lr"), final, log_x=True, log_y=True),
            dots("val loss against routed experts", experts, final, layers, log_x=True, log_y=True),
            dots("val loss against balance-loss weight", wr.Config("moe_aux"), final, log_x=True, log_y=True),
            wr.ParallelCoordinatesPlot(title="settings and final loss", columns=[wr.ParallelCoordinatesPlotColumn(metric=m) for m in (layers, experts, wr.Config("lr"), wr.Config("moe_aux"), final)]),
        ], cols=2, w=12, h=8)),
        ws.Section(name="Router", panels=grid([
            curve("balance loss per layer (1 = every expert gets its share)", "train/moe_balance", smooth=0.6),
            curve("load imbalance ((busiest expert - mean) / mean, 0 = even)", "train/moe_imbalance", smooth=0.6),
        ], cols=2, w=12, h=7)),
        ws.Section(name="Throughput", panels=grid([curve("steps per second", "perf/steps_per_s", smooth=0.6)], cols=2, w=12, h=7)),
        ws.Section(name="Evals", panels=grid([dots(f"{t} {m} against active parameters", active, ev(t, m), log_x=True, log_y=m == "bpb") for t, m in scores])),
    ]
    # the annealed runs: the cooldown branches (a trunk has cooldown 0; `> 0` would be mapped to `>= 0`) of the MoE group, which has no token budget in its config (it is launched with --max-steps), and the dense 20-tokens-per-parameter ladder
    return sections, [BLOCK, GROUP.isin(["moe", "tpp", "lr"]), ws.Config("tokens_per_param").isin([0, 20]), ws.Config("cooldown") >= 1]


def sft() -> tuple[list[ws.Section], list]:
    sections = [
        note("**Supervised fine-tuning** on assistant content and turn endings. Legacy runs weight assistant tokens equally; "
             "reader-v1 weights conversations equally, so their loss curves are not directly comparable. "
             "Chat eval scores exact, independently authored instructions and records whether the model ends its turn."),
        ws.Section(name="Loss", is_open=True, panels=grid([
            curve("train assistant loss", "train/loss", smooth=0.9),
            curve("held-out assistant loss", "val/loss"),
            curve("held-out content loss", "val/loss_content"),
            curve("held-out turn-ending loss", "val/loss_end"),
            curve("gradient clipping fraction per epoch", "train/grad_clip_fraction_epoch"),
        ])),
        ws.Section(name="Instruction eval", is_open=True, panels=grid([
            wr.BarPlot(title="accuracy and turn ending", metrics=[
                wr.SummaryMetric("chat_eval/acc"), wr.SummaryMetric("chat_eval/end_rate"),
            ], orientation="h"),
            wr.BarPlot(title="grounded QA and turn ending", metrics=[
                wr.SummaryMetric("grounded_chat_eval/passage_qa/acc"), wr.SummaryMetric("grounded_chat_eval/end_rate"),
            ], orientation="h"),
        ])),
    ]
    return sections, [GROUP == "sft"]


def grpo() -> tuple[list[ws.Section], list]:
    sections = [
        note("**Reader GRPO.** `train/reward` covers accepted mixed correct/incorrect groups; `train/reward_all` covers all sampled groups. "
             "One on-policy update per batch leaves policy-ratio clipping inactive; gradient norm clipping remains active. "
             "The default 80-group search cap aborts the update if too few mixed groups are found."),
        ws.Section(name="Learning", is_open=True, panels=grid([
            curve("loss", "train/loss"),
            curve("KL to reference", "train/kl"),
            curve("reward (accepted mixed groups only)", "train/reward"),
            curve("reward (all sampled groups)", "train/reward_all"),
        ])),
        ws.Section(name="Search and timing", is_open=True, panels=grid([
            curve("mixed group rate", "train/mixed_rate"),
            curve("groups searched and learned", "train/search_groups", "train/learning_groups"),
            curve("search and learning seconds", "train/search_seconds", "train/learning_seconds"),
        ])),
    ]
    return sections, [GROUP == "grpo"]


VIEWS = {"training": ("Training", training), "evals": ("Evals", evals), "lr": ("LR sweep", lr), "tokens": ("Token budget", tokens), "moe": ("MoE vs dense", moe),
         "sft": ("SFT", sft), "grpo": ("GRPO", grpo)}


def build(entity: str, key: str) -> ws.Workspace:
    name, make = VIEWS[key]
    sections, filters = make()
    return ws.Workspace(entity=entity, project=PROJECT, name=name, sections=sections, runset_settings=ws.RunsetSettings(filters=ws.And(*filters)))


def describe(view: ws.Workspace) -> None:
    print(f"{view.name}: runs where {view.runset_settings.filters}")
    for s in view.sections:
        print(f"  {s.name}: " + ", ".join(f"{type(p).__name__}({getattr(p, 'title', None) or ''})" for p in s.panels))


def run_workspace(cfg: WorkspaceConfig) -> None:
    keys = cfg.views or tuple(VIEWS)
    if cfg.dry_run:
        for key in keys:
            describe(build(cfg.entity or "<entity>", key))
        return
    import wandb

    entity = cfg.entity or wandb.Api().default_entity
    state_file = runs_root(PROJECT) / "workspaces.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    for key in keys:
        view = build(entity, key)
        if key in state and not cfg.new:
            saved = ws.Workspace.from_url(state[key])  # rebuilt in place: the panels and the run filter are replaced, the view keeps its URL
            saved.sections, saved.runset_settings = view.sections, view.runset_settings
            saved.save()
            view = saved
            verb = "updated"
        else:
            view.save()
            verb = "created"
        state[key] = view.url
        print(f"{verb} {view.name}: {view.url}")
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2) + "\n")
