"""How often does one instrument attack exactly the same chord in eight bars?

Measure sounding attacks, so writing out a part and borrowing it cost the
same. Ignore dynamics and gates when identifying the chord. A secondary
count requires every note in the attack to be at the top velocity.
"""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from experiments.compare import write
from experiments.line_overlap import panel, training
from experiments.metrics import table
from experiments.stacking import Onsets

VERSION = 1
SPAN = 8
FLOORS = (3, 5)


class Chords(Onsets):
    def __init__(self, vocab):
        super().__init__(vocab)
        self.velocity = table(vocab, "Velocity")
        self.loudest = self.velocity.max()

    def attacks(self, rows):
        bar = rows[:, 0] == self.bar
        idx = np.flatnonzero(rows[:, 0] == self.note)
        pg = self.program[rows[idx, 2]]
        if (pg < -1).any() or (pg >= 128).any():
            raise ValueError("Unknown program")
        idx, pg = idx[pg >= 0], pg[pg >= 0]
        if not len(idx):
            return
        b = bar.cumsum()[idx] - 1
        tick = self.position[rows[idx, 1]]
        pitch = self.pitch[rows[idx, 3]]
        if (
            (b < 0).any()
            or (tick < 0).any()
            or (tick >= 64).any()
            or (pitch < 0).any()
            or (pitch >= 128).any()
        ):
            raise ValueError("Invalid attack")
        key = (b * 64 + tick) * 128 + pg
        # Keep the strongest velocity for unison notes on the same program.
        order = np.argsort(key * 128 + pitch, kind="stable")
        key = key[order]
        pitch = pitch[order]
        top = self.velocity[rows[idx[order], 4]] == self.loudest
        unique = np.r_[0, np.flatnonzero(np.diff(key * 128 + pitch)) + 1]
        top = np.logical_or.reduceat(top, unique)
        key, pitch = key[unique], pitch[unique]
        start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
        widths = np.diff(np.r_[start, len(key)])
        loud = np.logical_and.reduceat(top, start)
        for i in np.flatnonzero(widths >= min(FLOORS)):
            j = start[i]
            yield (
                int(key[j] // (128 * 64)) + 1,
                int(key[j] % 128),
                tuple(pitch[j : j + widths[i]].tolist()),
                bool(loud[i]),
            )

    def peak(self, rows):
        history = defaultdict(deque)
        best = {
            f"{mode}_{width}": {"count": 0}
            for mode in ("any", "loud")
            for width in FLOORS
        }
        for bar, pg, notes, loud in self.attacks(rows):
            for mode in ("any", "loud") if loud else ("any",):
                last = history[mode, pg, notes]
                last.append(bar)
                while last[0] <= bar - SPAN:
                    last.popleft()
                for width in FLOORS:
                    name = f"{mode}_{width}"
                    if len(notes) >= width and len(last) > best[name]["count"]:
                        best[name] = {
                            "count": len(last),
                            "first": last[0],
                            "last": bar,
                            "program": pg,
                            "pitches": notes,
                        }
        return best


def report(grid, songs, records=False):
    peaks = {}
    for seed, rows in songs:
        peaks[str(seed)] = grid.peak(rows)
    if not peaks:
        raise ValueError("Expected at least one piece")
    result = {"pieces": len(peaks)}
    for metric in next(iter(peaks.values())):
        x = np.asarray([s[metric]["count"] for s in peaks.values()])
        result[metric] = {
            "histogram": np.bincount(x).tolist(),
            "at_least": {str(n): int((x >= n).sum()) for n in (16, 24, 32, 40, 48, 56)},
            "maximum": int(x.max()),
        }
    if records:
        result["peaks"] = peaks
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", action="store_true")
    p.add_argument("folders", type=Path, nargs="*")
    args = p.parse_args()
    panels = {}
    with np.load(args.cache, allow_pickle=False) as data:
        grid = Chords(json.loads(str(data["vocab"])))
        source = str(data["source_sha256"])
        if args.reference:
            panels["train"] = enumerate(training(args.cache, data["train_lengths"]))
            panels["validation"] = enumerate(
                np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
            )
    panels.update({str(f): panel(f) for f in args.folders})
    if not panels:
        p.error("Supply generated panels or --reference")
    results = {}
    for name, items in panels.items():
        r = report(grid, items, records=name not in ("train", "validation"))
        results[name] = r
        print(name, r["pieces"], r["any_5"]["at_least"], flush=True)
    write(
        args.out,
        {"version": VERSION, "corpus": source, "bars": SPAN, "panels": results},
    )


if __name__ == "__main__":
    main()
