"""Screen non-drum attacks on General MIDI sound effects, zero-based 120–127."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import write
from experiments.line_overlap import panel, training
from experiments.stacking import Onsets

FIRST_EFFECT = 120


def describe(packed, bars):
    """Keep intros, sparse pieces and empty scores in the denominator."""
    bar, _, programs, _, counts = packed
    effects = programs >= FIRST_EFFECT
    first_music = int(bar[~effects].min()) if (~effects).any() else None
    result = {
        "non_drum": int(counts.sum()),
        "effects": int(counts[effects].sum()),
        "first_other_bar": first_music,
    }
    for length in (8, 16):
        prefix = bar <= length
        # A leading rest is allowed. At least one effect must actually sound.
        result[f"only_effects_{length}"] = bool(
            bars >= length and prefix.any() and effects[prefix].all()
        )
    return result


def measure(reader, grid, *, details=True):
    programs = np.zeros(128, dtype=np.int64)
    stats = dict.fromkeys(
        ["songs", "with_effects", "only_effects_8", "only_effects_16", "majority"], 0
    )
    songs = {}
    for seed, raw in reader:
        packed = grid.packed(raw)
        np.add.at(programs, packed[2], packed[-1])
        record = describe(packed, int((raw[:, 0] == grid.bar).sum()))
        stats["songs"] += 1
        stats["with_effects"] += int(record["effects"] > 0)
        for name in ("only_effects_8", "only_effects_16"):
            stats[name] += int(record[name])
        stats["majority"] += int(record["effects"] * 2 > record["non_drum"])
        if details or record["only_effects_8"]:
            songs[str(seed)] = record
    stats["effects"] = int(programs[FIRST_EFFECT:].sum())
    stats["non_drum"] = int(programs.sum())
    return {"stats": stats, "programs": programs.tolist(), "songs": songs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-train", action="store_true")
    parser.add_argument("folders", type=Path, nargs="*")
    args = parser.parse_args()
    panels = {}
    with np.load(args.cache, allow_pickle=False) as data:
        grid = Onsets(json.loads(str(data["vocab"])))
        source = str(data["source_sha256"])
        if args.include_train:
            panels["train"] = measure(
                enumerate(training(args.cache, data["train_lengths"])),
                grid,
                details=False,
            )
        rows = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
        panels["validation"] = measure(enumerate(rows), grid)
    for folder in args.folders:
        panels[str(folder)] = measure(panel(folder), grid)
    write(args.out, {"version": 1, "corpus": source, "panels": panels})
    for name, result in panels.items():
        print(name, result["stats"])


if __name__ == "__main__":
    main()
