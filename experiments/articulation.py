"""Find bursts of dense repeated attacks and overlapping keys in MIDI.

For each instrument and absolute pitch count consecutive attacks one grid
step apart (four attacks per notated quarter). Include runs crossing bar
lines. An eight-note run lasts at least two beats if the last note lasts
one tick. Keep repeated percussion hits separate. Also count when a pitched
key is struck before the previous note on that key is scheduled to end.
These statistics describe the arrangement, independent of soundfont.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.metrics import analyze_panel, table
from experiments.texture import Grid
from src.compound_codec import model_rows
from src.event_data import normalize


def runs(program, pitch, start, duration):
    """Intervals are half open. Exact adjacent releases are not overlaps."""
    empty = {
        "run4": None,
        "run8": None,
        "run16": None,
        "max_run": None,
        "max_run_program": None,
        "max_run_start": None,
        "max_run_pitch": None,
        "overlap": None,
        "neighbor": None,
    }
    if not len(start):
        return empty
    indices = np.lexsort((start, pitch, program))
    pg, key, time, length = (
        np.asarray(x)[indices] for x in (program, pitch, start, duration)
    )
    delta = np.diff(time)
    new = (np.diff(pg) != 0) | (np.diff(key) != 0)
    if np.any((~new) & (delta <= 0)) or np.any(length < 1):
        raise ValueError(
            "Expected distinct attacks for each key and positive durations"
        )
    groups = np.r_[0, np.flatnonzero(new | (delta != 1)) + 1, len(time)]
    size = np.diff(groups)
    index = size.argmax()
    begin = groups[index]
    # Consider the latest release of *any* earlier attack at this key.
    # Disjoint offsets allow a single cumulative maximum across all keys.
    origin = np.r_[0, np.cumsum(new)] * (1 + (time + length).max())
    playing = np.maximum.accumulate(time + length + origin)
    return {
        **{f"run{n}": float(size[size >= n].sum() / len(key)) for n in (4, 8, 16)},
        "max_run": int(size[index]),
        "max_run_program": int(pg[begin]),
        "max_run_pitch": int(key[begin]),
        "max_run_start": int(time[begin]),
        "overlap": float(np.sum(playing[:-1] > (time + origin)[1:]) / len(key)),
        "neighbor": float(np.sum((~new) & (delta == 1)) / len(key)),
    }


def analyze(rows, grid, *, complete=True, budget=128):
    bars = np.flatnonzero(rows[:, 0] == grid.bar)
    n = min(budget, max(0, len(bars) - int(not complete)))
    edges = np.r_[0, grid.meter[rows[bars[:n] + 1, 0]].cumsum()]
    body = rows[: bars[n]] if n < len(bars) else rows
    notes = body[:, 0] == grid.note
    events = body[notes]
    number = (body[:, 0] == grid.bar).cumsum()[notes] - 1
    time = edges[number] + grid.position[events[:, 1]]
    pg = grid.program[events[:, 2]]
    duration = grid.duration[events[:, 5]]
    if np.any(time >= edges[number + 1]) or np.any(time < edges[number]):
        raise ValueError("Unknown note position")
    out = {"bars": n}
    for prefix, cond, name in (
        ("", pg != -1, "Pitch"),
        ("drum_", pg == -1, "PitchDrum"),
    ):
        selected = events[cond]
        pitch = table(grid.vocab, name)[selected[:, 3]]
        if (pitch < 0).any():
            raise ValueError("Unknown pitch")
        for key, value in runs(pg[cond], pitch, time[cond], duration[cond]).items():
            out[prefix + key] = value
        out[prefix + "attacks"] = len(selected)
    return out


def evaluate(folder, grid):
    for seed in read(folder / "panel.json")["seeds"]:
        with np.load(folder / f"sample-{seed}.npz", allow_pickle=False) as data:
            rows = data["rows"]
        ended = len(rows) and rows[-1, 0] == grid.vocab["EOS_None"]
        clean = normalize(rows, grid.vocab, "ordered")
        yield seed, analyze(clean, grid, complete=bool(ended))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    def save(path, records):
        result = analyze_panel(records)
        write(path, result)
        print(
            path,
            *(
                f"{k}={s['median']:.4f}/{s['q90']:.4f}"
                for k, s in result["stats"].items()
                if k
                in {"run8", "run16", "max_run", "drum_max_run", "overlap", "neighbor"}
            ),
            flush=True,
        )

    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        grid = Grid(vocab)
        if args.reference:
            songs = np.split(
                data["validation"], data["validation_lengths"].cumsum()[:-1]
            )
            save(
                args.reference,
                (
                    (
                        i,
                        analyze(
                            normalize(x[model_rows(x, vocab)], vocab, "ordered"), grid
                        ),
                    )
                    for i, x in enumerate(songs)
                ),
            )
    for folder in args.folders:
        save(folder / "articulation.json", evaluate(folder, grid))


if __name__ == "__main__":
    main()
