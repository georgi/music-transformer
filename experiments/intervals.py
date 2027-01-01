"""Localize pitch relationships to instruments, onsets and recalled parts.

Count one pair per tick of overlap between two pitched notes. Report adjacent
pitch classes among non-unisons, with octaves also treated as unisons. Unlike
texture.py, doubled notes on different instruments keep their separate votes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.metrics import analyze_panel
from experiments.texture import Grid
from src import score_codec as sc


def pairs(start, end):
    """Unordered pairs, excluding notes that only touch at the boundary."""
    order = np.argsort(start, kind="stable")
    stop = np.searchsorted(start[order], end[order])
    n = stop - np.arange(len(order)) - 1
    i = np.repeat(np.arange(len(order)), n)
    j = stop[i] + np.arange(len(i)) - n.cumsum()[i]
    return order[i], order[j]


def describe(start, end, program, pitch, reused):
    i, j = pairs(start, end)
    duration = np.minimum(end[i], end[j]) - start[j]
    distance = np.abs(pitch[i] - pitch[j])
    distinct = distance % 12 != 0
    near = (distance % 12 == 1) | (distance % 12 == 11)
    same = program[i] == program[j]
    attack = start[i] == start[j]
    count = reused[i].astype(int) + reused[j]
    out = {}
    for label, mask in {
        "all": distinct,
        "within": same,
        "within_attack": same & attack,
        "within_held": same & ~attack,
        "cross": ~same,
        "cross_attack": ~same & attack,
        "cross_held": ~same & ~attack,
        "written_pair": ~same & (count == 0),
        "mixed_pair": ~same & (count == 1),
        "recalled_pair": ~same & (count == 2),
    }.items():
        valid = distinct & mask
        mass = int(duration[valid].sum())
        out[label + "_ticks"] = mass
        out[label] = float(duration[valid & near].sum() / mass) if mass else None
    return out


def analyze(raw, rows, grid, budget=128):
    """Join expanded chronological notes to the actual choice for their part."""
    complete = raw[-1, sc.KIND] in (sc.EOS, sc.MORE)
    bars = np.flatnonzero(rows[:, 0] == grid.bar)
    n = min(budget, max(0, len(bars) - int(not complete)))
    ticks = grid.meter[rows[bars[:n] + 1, 0]]
    edges = np.r_[0, ticks.cumsum()]
    keep = (rows[:, 0] == grid.note) & (grid.program[rows[:, 2]] != -1)
    measure = (rows[:, 0] == grid.bar).cumsum() - 1
    keep &= measure < n
    notes, b = rows[keep], measure[keep]
    pg = grid.program[notes[:, 2]]
    pitch = grid.pitch[notes[:, 3]]
    start = edges[b] + grid.position[notes[:, 1]]
    end = np.minimum(edges[-1], start + grid.duration[notes[:, 5]])
    lookup = np.zeros((len(bars), sc.PROGRAMS + 1), int)
    parts = raw[raw[:, sc.KIND] == sc.TRACK]
    lookup[parts[:, sc.MEASURE] - 1, parts[:, sc.A]] = parts[:, sc.B]
    lag = lookup[b, pg + 2] - sc.NEW
    if (lag < 0).any() or (end <= start).any() or (pitch < 0).any():
        raise ValueError("Invalid expanded score or missing part")
    return describe(start, end, pg, pitch, lag > 0)


def reference(cache, codec, grid):
    with np.load(cache, allow_pickle=False) as data:
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    for j, song in enumerate(songs):
        # A first training window has the same reset of the dictionary as a
        # continuation-free generated song. Retain the common 128-bar cap.
        score = next(codec.windows(song))
        yield j, analyze(score, codec.decode(score), grid)


def generated(folder, grid):
    for seed in read(folder / "panel.json")["seeds"]:
        base = folder / f"sample-{seed}"
        with (
            np.load(base.with_suffix(".npz"), allow_pickle=False) as full,
            np.load(base.with_suffix(".score.npz"), allow_pickle=False) as packed,
        ):
            yield seed, analyze(packed["score"], full["rows"], grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
    grid = Grid(vocab)

    def save(path, records):
        result = analyze_panel(records)
        write(path, result)
        print(
            path,
            " ".join(
                f"{k}={v['median']:.3f}"
                for k, v in result["stats"].items()
                if not k.endswith("_ticks")
            ),
            flush=True,
        )

    if args.reference:
        save(args.reference, reference(args.cache, sc.ScoreCodec(vocab), grid))
    for folder in args.folders:
        save(folder / "intervals.json", generated(folder, grid))


if __name__ == "__main__":
    main()
