"""Optional, local synthetic prose pilot; not a general-purpose corpus generator.

At most 48 short documents, with at most eight uses of each narrative pattern.
These deliberately repetitive synthetic texts are unsuitable for a large run.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterator

import tyro


VERSION = "context-pilot-v1"
FAMILIES = ("observatory", "theatre", "watershed")
PATTERNS = 2
PATTERN_CAP = 8
FAMILY_CAP = PATTERNS * PATTERN_CAP
MAX_DOCUMENTS = len(FAMILIES) * FAMILY_CAP


@dataclass
class Config:
    output: Path  # New JSONL file; an existing file is never replaced.
    count: int = 24  # Number of documents, from 1 through 48.
    seed: int = 0  # Reproducible local random seed.


def _state(family: str, values: tuple[int, int, int]) -> dict:
    """Build and check the latent state before rendering any prose."""
    a, b, c = values
    if not (2 <= a <= 7 and 2 <= b <= 7 and 2 <= c <= 7):
        raise ValueError("State values must be in range")
    if family == "observatory":
        state = {"initial": a + b, "removed": a, "added": c, "final": b + c}
        if state["initial"] - state["removed"] + state["added"] != state["final"]:
            raise ValueError("Invalid observatory inventory")
    elif family == "theatre":
        state = {"first": a, "second": b, "replacement": c, "total": a + c}
        if state["total"] != state["first"] + state["replacement"]:
            raise ValueError("Invalid theatre schedule")
    elif family == "watershed":
        state = {"upstream": a + b, "diverted": a, "rain": c, "downstream": b + c}
        if state["upstream"] - state["diverted"] + state["rain"] != state["downstream"]:
            raise ValueError("Invalid watershed balance")
    else:
        raise ValueError(f"Unknown family: {family}")
    return state


def _render(family: str, pattern: int, s: dict) -> str:
    if family == "observatory":
        if pattern == 0:
            return (f"The observatory kept {s['initial']} glass plates in its dark cabinet. "
                    f"A conservator removed {s['removed']} for repair, leaving the rest in place. "
                    f"After {s['added']} newly coated plates were added, the cabinet held {s['final']}. "
                    "The repaired plates remained elsewhere and were not included in that count.")
        return (f"At the observatory, an inventory began with {s['initial']} glass plates. "
                f"Damage sent {s['removed']} of them to conservation; the others stayed in the dark cabinet. "
                f"The next delivery brought {s['added']} plates into that cabinet, raising its stock to {s['final']}. "
                "The conservation bench was still holding the damaged ones.")
    if family == "theatre":
        if pattern == 0:
            return (f"A theatre allotted {s['first']} minutes to the opening movement and {s['second']} to the closing movement. "
                    f"Rehearsal exposed a problem with the latter, so the director replaced it with a {s['replacement']}-minute movement. "
                    f"The opening stayed as planned; together the two movements now occupied {s['total']} minutes. "
                    "The discarded closing movement was no longer part of the programme.")
        return (f"The theatre programme originally paired an opening of {s['first']} minutes with a closing piece of {s['second']}. "
                f"After rehearsal, a new closing piece lasting {s['replacement']} minutes took the old one's place. "
                f"With the opening unchanged, the revised pair lasted {s['total']} minutes. "
                "Stagehands used the revised duration when arranging the interval.")
    if family == "watershed":
        if pattern == 0:
            return (f"A watershed survey measured {s['upstream']} units of water entering a channel. "
                    f"An irrigation gate diverted {s['diverted']} units before the channel reached a rain gauge. "
                    f"Rain then contributed {s['rain']} units, so the downstream flow was {s['downstream']} units. "
                    "The diverted water went to fields and did not return to the channel.")
        return (f"Upstream flow in a watershed amounted to {s['upstream']} units. "
                f"Fields received {s['diverted']} units through a diversion, leaving the remainder in the channel. "
                f"Farther along, rain supplied another {s['rain']} units; the downstream survey therefore recorded {s['downstream']}. "
                "That downstream figure excludes the water sent to the fields.")
    raise ValueError(f"Unknown family: {family}")


def documents(count: int, seed: int) -> Iterator[dict]:
    """Stream balanced documents with unique states and bounded near-templates."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= MAX_DOCUMENTS:
        raise ValueError(f"count must be between 1 and {MAX_DOCUMENTS}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    pools = {}
    for family in FAMILIES:
        pool = list(product(range(2, 8), repeat=3))
        rng.shuffle(pool)
        pools[family] = iter(pool)
    for index in range(count):
        family = FAMILIES[index % len(FAMILIES)]
        ordinal = index // len(FAMILIES)
        pattern = ordinal % PATTERNS
        values = next(pools[family])
        state = _state(family, values)
        yield {
            "text": _render(family, pattern, state),
            # All related pilot examples stay on one side of ImportSources' split.
            "group": f"{VERSION}:{family}",
            "provenance": {
                "generator": VERSION, "seed": seed, "index": index,
                "family": family, "pattern": pattern, "state": state,
            },
        }


def main(cfg: Config) -> None:
    # Validate before creating the file, including for a zero-length request.
    if not isinstance(cfg.count, int) or isinstance(cfg.count, bool) or not 1 <= cfg.count <= MAX_DOCUMENTS:
        raise ValueError(f"count must be between 1 and {MAX_DOCUMENTS}")
    if not isinstance(cfg.seed, int) or isinstance(cfg.seed, bool):
        raise ValueError("seed must be an integer")
    with cfg.output.open("x", encoding="utf-8") as out:
        for document in documents(cfg.count, cfg.seed):
            out.write(json.dumps(document, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(tyro.cli(Config))
