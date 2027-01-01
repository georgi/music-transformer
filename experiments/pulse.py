"""Find persistent accompaniment in the expanded, audible score.

Analyze a pitched program as a whole and each drum sound separately. A
rhythmic cycle can survive a new chord, dynamics or note length. Measure
an exact attack cycle separately to distinguish these two kinds of reuse.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.metrics import analyze_panel, table
from experiments.texture import Grid
from src.compound_codec import model_rows


def longest(sequence, meters, *, minimum=8, timings=None):
    """Find a cycle with no empty bars and at least two strikes per bar on average."""
    best = None
    if timings is None:
        timings = sequence
    for lag in (1, 2, 4):
        run = active = 0
        for i, events in enumerate(sequence):
            if not events or (i and meters[i] != meters[i - 1]):
                active = run = 0
            active += int(bool(events))
            if active <= lag or sequence[i - lag] != events:
                run = 0
                continue
            run += 1
            length = run + lag
            if length < max(minimum, 3 * lag) or (best and length <= best["bars"]):
                continue
            if sum(map(len, timings[i - lag + 1 : i + 1])) < 2 * lag:
                continue
            best = {"bars": length, "start": i + 2 - length, "end": i + 1, "lag": lag}
    return best


def analyze(rows, grid, *, complete=True, limit=128):
    bars = np.flatnonzero(rows[:, 0] == grid.bar)
    n = min(max(0, len(bars) - int(not complete)), limit)
    out = {"bars": n}
    best = {}
    if n:
        meters = rows[bars[:n] + 1, 0].tolist()
        x = rows[: bars[n]] if n < len(bars) else rows
        q = x[:, 0] == grid.note
        measure = (x[:, 0] == grid.bar).cumsum()[q] - 1
        notes = x[q]
        pg = grid.program[notes[:, 2]]
        pos = grid.position[notes[:, 1]]
        drum = table(grid.vocab, "PitchDrum")
        pitch = np.where(pg == -1, drum[notes[:, 3]], grid.pitch[notes[:, 3]])
        voices = {}
        for bar, program, tick, key in np.column_stack(
            (measure, pg, pos, pitch)
        ).tolist():
            if bar < 0:
                raise ValueError("Note before the first bar")
            voice = ("drum", key) if program == -1 else ("pitched", program)
            if voice not in voices:
                voices[voice] = [set() for _ in range(n)]
            voices[voice][bar].add((tick, key))
        for (role, code), seq in sorted(voices.items()):
            timings = [{t for t, _ in bar} for bar in seq]
            tests = (
                [("drum", timings)]
                if role == "drum"
                else [("rhythm", timings), ("attack", seq)]
            )
            for name, items in tests:
                # Require two distinct onset times per bar, also for chords.
                hit = longest(items, meters, timings=timings)
                best.setdefault(name, None)
                if hit and (best[name] is None or hit["bars"] > best[name]["bars"]):
                    best[name] = {**hit, "code": code}
    for mode in ("drum", "rhythm", "attack"):
        out[mode + "_span"] = (
            None if mode not in best else (best[mode] or {}).get("bars", 0)
        )
    return out, best


def save(path, records, grid):
    outcomes, cases = {}, {}
    for seed, rows, complete in records:
        outcomes[seed], cases[seed] = analyze(rows, grid, complete=complete)
    stats = analyze_panel(outcomes.items())
    write(path, {**stats, "cases": cases})
    print(
        path,
        {k: (v["n"], v["median"], v["q90"]) for k, v in stats["stats"].items()},
        flush=True,
    )


def panel(folder, grid):
    for seed in read(folder / "panel.json")["seeds"]:
        with np.load(folder / f"sample-{seed}.npz", allow_pickle=False) as data:
            rows = data["rows"]
        ended = len(rows) and rows[-1, 0] == grid.vocab["EOS_None"]
        yield seed, rows, bool(ended)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        grid = Grid(vocab)
        if args.reference:
            songs = np.split(
                data["validation"], data["validation_lengths"].cumsum()[:-1]
            )
            save(
                args.reference,
                ((i, x[model_rows(x, vocab)], True) for i, x in enumerate(songs)),
                grid,
            )
    for folder in args.folders:
        save(folder / "pulse.json", panel(folder, grid), grid)


if __name__ == "__main__":
    main()
