"""When does another player take over a line or add rhythmic variety?

Use the upper pitch at each pitched instrument's attack, grouping chord tones.
Operate on expanded, complete bars so that repeat signs are inaudible here.
"""

import argparse
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np

from experiments.compare import write
from experiments.metrics import analyze_panel
from experiments.motif import Timeline, generated, windows


def transfers(parts, width, *, exclude=None):
    """Find a line moving entirely to players who have never played it.

    The closest previous occurrence must start at least eight bars earlier
    and finish four quarter notes before the next start. Treat simultaneous
    doublings as one group so the old line plus an extra voice cannot qualify.
    """
    history = {}
    first = None
    moved = set()
    returned = set()
    by_line = sorted(windows(parts, width), key=itemgetter(4, 6, 0))
    for (base, shape, tick), rows in groupby(by_line, key=itemgetter(4, 6, 0)):
        now = list(rows)
        bar = now[0][1]
        players = {r[2] for r in now}
        key = base, shape
        previous, heard = history.get(key, ([], set()))
        # A chordal occurrence also counts as having heard the line.
        history[key] = now, heard | players
        if previous:
            start, source, _, _, _, last, _ = previous[0]
            if bar - source >= 8 and tick - last >= 32:
                attacks = {(r[2], j) for r in now for j in range(r[3], r[3] + width)}
                returned.update(attacks)
                if players.isdisjoint(heard):
                    if exclude:
                        previous = [
                            r
                            for r in previous
                            if not any((r[2], r[0] + dt) in exclude for dt, _ in shape)
                        ]
                        now = [
                            r
                            for r in now
                            if not any((r[2], r[0] + dt) in exclude for dt, _ in shape)
                        ]
                        attacks = {
                            (r[2], j) for r in now for j in range(r[3], r[3] + width)
                        }
                    if not previous or not now:
                        continue
                    moved.update(attacks)
                    if first is None or tick < first["ticks"][1]:
                        first = {
                            "bars": [source + 1, bar + 1],
                            "ticks": [start, tick],
                            "from": sorted(r[2] for r in previous),
                            "to": sorted(r[2] for r in now),
                            "attacks": [[dt, p + base] for dt, p in shape],
                        }
    return {
        "return": bool(returned),
        "handoff": bool(moved),
        "moved": len(moved),
        "returned": len(returned),
        "coverage": len(moved) / max(1, sum(map(len, parts.values()))),
    }, first


def quarters(parts, four, starts, width):
    """Detect long passages with almost no off-beat pitched attacks.

    Each program contributes at most one attack at an instant. Require
    >=15/16 of beats covered, and >=15/16 of attacks on those beats.
    The denominator excludes songs with no window of this many 4/4 bars.
    """
    if len(four) < width:
        return None, None
    counts = np.zeros((len(four), 16), dtype=int)
    for line in parts.values():
        for t, b, _ in line:
            if four[b]:
                slot, remainder = divmod(t - starts[b], 2)
                if remainder or not 0 <= slot < 16:
                    raise ValueError("Invalid 4/4 attack")
                counts[b, slot] += 1

    def totals(x):
        prefix = np.r_[0, x.cumsum()]
        return prefix[width:] - prefix[:-width]

    eligible = totals(four) == width
    if not eligible.any():
        return None, None
    on = counts[:, ::4]
    covered = totals((on > 0).sum(axis=1))
    straight = totals(on.sum(axis=1))
    total = totals(counts.sum(axis=1))
    hit = eligible & (16 * covered >= 15 * width * 4) & (16 * straight >= 15 * total)
    if not hit.any():
        return False, None
    i = int(np.flatnonzero(hit)[0])
    return True, {
        "bars": [i + 1, i + width],
        "beats": int(covered[i]),
        "on": int(straight[i]),
        "attacks": int(total[i]),
    }


def chord_attacks(grid, rows, meters, starts):
    """Find program and tick pairs with multiple distinct pitches at the onset."""
    groups = {}
    bar = (rows[:, 0] == grid.bar).cumsum() - 1
    valid = (rows[:, 0] == grid.note) & (bar >= 0) & (bar < len(meters))
    measure = bar[valid]
    notes = rows[valid]
    positions = grid.position[notes[:, 1]]
    times = starts[measure] + positions * grid.units[meters[measure]]
    for pg, t, pitch in zip(
        grid.program[notes[:, 2]].tolist(),
        times.tolist(),
        notes[:, 3].tolist(),
        strict=True,
    ):
        if pg >= 0:
            groups.setdefault((pg, t), set()).add(pitch)
    return {k for k, p in groups.items() if len(p) > 1}


def evaluate(grid, songs, horizon=64, *, from_cache=False):
    records, examples = {}, {}
    for seed, rows in songs:
        parts, n = grid.lines(rows, horizon, from_cache=from_cache)
        meters = rows[np.flatnonzero(rows[:, 0] == grid.bar)[:n] + 1, 0]
        four = meters == grid.vocab["TimeSig_4/4"]
        starts = np.r_[0, grid.ticks[meters].cumsum()[:-1]]
        record = {"bars": n, "attacks": sum(map(len, parts.values()))}
        examples[seed] = {}
        chords = None
        for width in (8, 12):
            rates, case = transfers(parts, width)
            record.update({f"{k}_{width}": v for k, v in rates.items()})
            if case:
                examples[seed][f"handoff_{width}"] = case
                if chords is None:
                    chords = chord_attacks(grid, rows, meters, starts)
                _, solo = transfers(parts, width, exclude=chords)
                if solo:
                    examples[seed][f"single_{width}"] = solo
            record[f"single_{width}"] = f"single_{width}" in examples[seed]
        for width in (16, 32):
            value, case = quarters(parts, four, starts, width)
            record[f"quarters_{width}"] = value
            if case:
                examples[seed][f"quarters_{width}"] = case
        records[seed] = record
    return dict(
        analyze_panel(records.items()), version=2, horizon=horizon, first=examples
    )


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

    def save(path, songs, *, from_cache=False):
        result = evaluate(grid, songs, args.horizon, from_cache=from_cache)
        write(path, result)
        totals = []
        for key in (
            "return_8",
            "handoff_8",
            "handoff_12",
            "quarters_16",
            "quarters_32",
        ):
            values = [s[key] for s in result["songs"].values() if s[key] is not None]
            totals.append(f"{key}={sum(values)}/{len(values)}")
        print(path, *totals, flush=True)

    with np.load(args.cache, allow_pickle=False) as d:
        grid = Timeline(json.loads(str(d["vocab"])))
        if args.reference:
            songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
            save(args.reference, enumerate(songs), from_cache=True)
    for folder in args.folders:
        save(folder / f"ensemble-{args.horizon}.json", generated(folder))


if __name__ == "__main__":
    main()
