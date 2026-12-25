# zoo

Personal ML experiments by one person. These rules hold everywhere; `play/` and `projects/` each add their own. Before creating or changing anything in one of them, read its `CLAUDE.md`.

## Where things go

- `play/`: quick ideas and things built to learn. The user's own space: one plain-PyTorch file per idea. A new idea starts here unless the user says otherwise.
- `projects/<name>/`: serious work and apps. An idea moves here when real training runs need comparing.
- `src/zoo/`: code that two or more projects share. Its modules are listed in `projects/CLAUDE.md`; update that list when they change.
- `LOG.md`: the index of what was asked and learned, one row per question, newest first. When a question gets an answer, add a row, null and inconclusive results included. Record only results that were measured, with their caveats, and link the details.
- `README.md`: the list of projects and their status (active, paused, done). Update it when a status changes. Aim for two active projects at most: before starting a third, ask which one to pause.

## Running code

- Never run training, embedding, download, or other pipeline scripts unless the user says it's okay. That okay lasts for the rest of the session. Without it, write the code and hand it off with the exact command for the user to run.
- Cheap checks don't need permission: imports, `--help`, a tiny CPU forward pass.
- Only real training runs in `projects/` use W&B. Everything else logs to CSV.
- Use uv for everything: `uv run ...` and `uv add ...`. Never use pip.

## Storage

- The Linux box has a big disk at `/mnt/ai`; a Mac checkout has no `/mnt/ai`, and there `data/` and `runs/` are ordinary gitignored folders. The next two rules are for the Linux box.
- Use `/mnt/ai` (the big disk) for everything large: datasets and caches in `/mnt/ai/zoo/data` (`DATA_ROOT`), runs and checkpoints in `/mnt/ai/zoo/runs` (`RUNS_ROOT`), HF downloads in `/mnt/ai/data/hf` (`HF_HOME`). The local disk is small: nothing big goes on it, the temporary files of a big job included.
- `data/` and `runs/` in the repo are symlinks (gitignored) to `/mnt/ai/zoo/data` and `/mnt/ai/zoo/runs`, so the files can be browsed and run outputs viewed from the editor. Write to `data/…` and `runs/…` as usual and never replace a symlink with a real directory. Before a big write, and on a fresh checkout, check `readlink -f data runs` and `df -h`; if one is a real directory, move its contents to `/mnt/ai` and recreate the symlink first.
- Cheap CPU checks that make a run directory point `ZOO_RUNS_ROOT` at the scratchpad.

## Git

- Use atomic conventional commits, with the project as the scope when there is one: `feat(gpt): ...`, `feat(play): ...`, `docs(digitnet): ...`, `build: ...`.
- Commit only when asked.
- Never create a branch, local or remote, for any reason: not for a feature, a fix, a review or a tool's default flow (such as Codex's `codex/...` branches). Work and commit on `main`. If a tool creates a branch, merge its commits into `main` and delete the branch.
- Commits are SSH-signed. Don't use history-rewriting tools that strip signatures (e.g. `git filter-branch`); if you rewrite history, re-sign it.
