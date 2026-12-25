# play

The user's own space for trying ideas by hand. These rules are on top of the root `CLAUDE.md`; the ones in `projects/CLAUDE.md` do not apply here.

## A play file

- One file per idea, plain PyTorch, run with `uv run play/<name>.py`. Settings are constants at the top. No Lightning, W&B, tyro, tests or README.
- Each run writes its metrics to its own `play/results/<file name>/<start time>.csv`, one row per evaluation, with a copy of the script beside it (`.py`). Runs never overwrite each other. `--save` also writes the final weights there (`.pt`, gitignored). Commit the ones worth keeping with the file, so results can be compared later.
- Before training, print the model's parameter count and the FLOPs of one forward pass on one example (`count_flops` in `play/gpt.py`; count on the CPU, because on MPS the counter silently skips attention).
- The docstring starts with `Question:` and ends with `Answer:`. Fill in the answer when it is known and add a row to `LOG.md`.
- Copying is fine: `cp play/gpt.py play/my_idea.py` and edit. Don't factor shared code out of play files, and don't import one from another.
- Keep it small enough to run in minutes: a toy task or a tiny dataset. Downloads go to `play/.data/` (gitignored).
- Running a play file is a training run, so it needs the user's okay. `--save` is the only flag; settings stay constants. The cheap check is to import the file and call the model on random tokens.
- Compare against a baseline with the same seed, data and step count, changing one thing at a time.
- Messy is fine, and so are ideas that failed. They get committed too.

## How AI helps here

- The user writes the idea itself. Set up the data, the training loop and the plots, and leave a clearly marked `TODO` where the idea goes, unless the user asks for that part too.
- Make the smallest change that does what was asked. Don't tidy, rename, restructure or generalize the user's code, and don't add options for cases nobody asked about.
- When something is wrong, point to the line and explain why before offering a fix.
- Prefer code that shows the maths over code that is fast or clever.

## Moving on

- When real training runs need comparing, propose a project. Rewrite the idea to fit `projects/CLAUDE.md` rather than moving the file, and leave the play file where it is.
