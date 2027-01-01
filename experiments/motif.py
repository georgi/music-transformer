"""Measure cross-bar returns of a line, allowing key and instrument changes.

These are exact translated attacks on a program's upper envelope. They need
not be the main melody. In particular a varied accompaniment can qualify.
Timing uses eighths of a quarter note across both supported denominators.
"""

import argparse
import json
from collections import defaultdict
from itertools import groupby, pairwise
from operator import itemgetter
from pathlib import Path

import numpy as np

from experiments.metrics import analyze_panel, table

VERSION = 2


class Timeline:
    def __init__(self, vocab):
        self.vocab = vocab
        self.position = table(vocab, "Position")
        self.program = table(vocab, "Program")
        self.pitch = table(vocab, "Pitch")
        self.bar, self.note = vocab["Bar_None"], vocab["MASK_None"]
        self.units = np.zeros(len(vocab) + 1, dtype=int)
        self.ticks = np.zeros_like(self.units)
        for key, i in vocab.items():
            if key.startswith("TimeSig_"):
                num, den = map(int, key.split("_")[1].split("/"))
                if den not in (4, 8):
                    raise ValueError("Unsupported resolution")
                self.units[i] = 8 // den
                self.ticks[i] = self.units[i] * 4 * num

    def lines(self, rows, horizon=64, *, from_cache=False):
        bars = np.flatnonzero(rows[:, 0] == self.bar)
        # A cached song has an external length and no EOS. A generated
        # stream without EOS can stop in the middle of the final measure.
        complete = from_cache or (
            len(rows) > 0 and rows[-1, 0] == self.vocab["EOS_None"]
        )
        n = max(0, min(horizon, len(bars) - int(not complete)))
        if not n:
            return {}, n
        if bars[n - 1] + 1 >= len(rows):
            raise ValueError("Missing meter")
        meter = rows[bars[:n] + 1, 0]
        width = self.ticks[meter]
        if (width <= 0).any():
            raise ValueError("Unknown meter")
        edges = np.r_[0, width.cumsum()]
        events = rows[: bars[n]] if n < len(bars) else rows
        note = (events[:, 0] == self.note) & (events[:, 2] != self.vocab["Program_-1"])
        t = (events[:, 0] == self.bar).cumsum()[note] - 1
        positions = self.position[events[note, 1]]
        pg = self.program[events[note, 2]]
        pitch = self.pitch[events[note, 3]]
        tick = edges[t] + positions * self.units[meter[t]]
        if (
            np.any(t < 0)
            or np.any(positions < 0)
            or np.any(pg < 0)
            or np.any(pitch < 0)
            or np.any(tick >= edges[t + 1])
        ):
            raise ValueError("Unsupported onset")
        parts = defaultdict(dict)
        for p, m, k, y in zip(
            pg.tolist(), t.tolist(), tick.tolist(), pitch.tolist(), strict=True
        ):
            current = parts[p].get(k)
            if current is None or y > current[1]:
                parts[p][k] = (m, y)
        return {
            p: [(tick, *line[tick]) for tick in sorted(line)]
            for p, line in parts.items()
        }, n


def windows(parts, width):
    """Keep distinct programs separate, without selecting a melody by hand."""
    for p, line in parts.items():
        for i in range(len(line) - width + 1):
            first, bar, base = line[i]
            last, end, _ = line[i + width - 1]
            if end == bar or last - first < 24:
                continue
            notes = line[i : i + width]
            if len({pitch % 12 for _, _, pitch in notes}) < 4:
                continue
            if any(b[0] - a[0] > 16 for a, b in pairwise(notes)):
                continue
            fingerprint = tuple((u - first, v - base) for u, _, v in notes)
            yield (first, bar, p, i, base, last, fingerprint)


def recurrence(parts, width):
    """Suppress continuous ostinatos. Count each later attack at most once."""
    last_seen = {}
    later = set()
    same = set()
    moved = set()
    first_match = None
    for t, group in groupby(sorted(windows(parts, width)), key=itemgetter(0)):
        # Treat simultaneous doublings as one time, retaining all programs.
        current = defaultdict(list)
        for item in group:
            _, b, p, i, y, _, key = item
            current[key].append(item)
            history = last_seen.get(key)
            if not history or b - history[0][1] < 8 or t - history[0][5] < 32:
                continue
            past = min(
                history,
                key=lambda r: (r[2] != p or r[4] != y, r[2] != p, abs(r[4] - y)),
            )
            a, source, q, _, base, _, _ = past
            transposed = y != base
            changed = p != q
            attacks = {(p, k) for k in range(i, i + width)}
            later.update(attacks)
            (moved if changed or transposed else same).update(attacks)
            if first_match is None:
                first_match = {
                    "bars": [source + 1, b + 1],
                    "ticks": [a, t],
                    "programs": [q, p],
                    "semitones": y - base,
                    "attacks": [[dt, dy + y] for dt, dy in key],
                }
        last_seen.update(current)
    total = sum(map(len, parts.values()))
    return {
        "heard": bool(later),
        "coverage": len(later) / max(1, total),
        "with_change": bool(moved),
        "changed_only": len(moved - same) / max(1, total),
    }, first_match


def evaluate(grid, songs, horizon=64, *, from_cache=False):
    records = {}
    examples = {}
    for seed, rows in songs:
        parts, n = grid.lines(rows, horizon, from_cache=from_cache)
        record = {"bars": n, "attacks": sum(map(len, parts.values()))}
        examples[seed] = {}
        for width in (8, 12):
            result, example = recurrence(parts, width)
            record.update({f"{k}_{width}": v for k, v in result.items()})
            if example:
                examples[seed][str(width)] = example
        records[seed] = record
    return dict(
        analyze_panel(records.items()), version=VERSION, horizon=horizon, first=examples
    )


def generated(folder):
    for seed in json.loads((folder / "panel.json").read_text())["seeds"]:
        with np.load(folder / f"sample-{seed}.npz", allow_pickle=False) as d:
            yield seed, d["rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--horizon", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.horizon <= 256:
        parser.error("Choose a horizon from 1 to 256 bars")

    def report(path, records, *, from_cache=False):
        result = evaluate(grid, records, args.horizon, from_cache=from_cache)
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(
            path,
            result["count"],
            *(
                f"{key}={value['mean']:.4f}"
                for key, value in result["stats"].items()
                if key not in ("bars", "attacks")
            ),
            flush=True,
        )

    with np.load(args.cache, allow_pickle=False) as d:
        grid = Timeline(json.loads(str(d["vocab"])))
        if args.reference:
            songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
            report(args.reference, enumerate(songs), from_cache=True)
    for folder in args.folders:
        report(folder / f"motifs-{args.horizon}.json", generated(folder))


if __name__ == "__main__":
    main()
