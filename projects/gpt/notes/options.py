"""`cli.py figures`'s flags, apart from `figures.py` so that `cli.py` does not import matplotlib."""

from dataclasses import dataclass
from pathlib import Path

from zoo.paths import runs_root


@dataclass
class Figures:
    out: Path = Path(__file__).resolve().parent / "assets"  # where the PNGs go
    runs: Path = runs_root("gpt")  # run folders of the project
    tables: bool = True  # also print the markdown tables of the note
