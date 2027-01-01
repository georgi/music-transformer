"""Count distinct new pitches in four consecutive grid positions, per instrument."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.line_overlap import panel, training
from experiments.rollout_audit import readers
from experiments.stacking import Onsets
from src import score_codec as sc
from src.score_onsets import LAKH_Q999

VERSION = 1
GRID = 4
MAX_COUNT = GRID * sc.PITCHES


def beats(grouped):
    """Keep distinct ticks, including a re-attack of the same pitch."""
    bar, pos, pg, _, width = grouped
    if not len(width):
        return (np.empty(0, dtype=int),) * 5
    key = (bar * 16 + pos // GRID) * 128 + pg
    order = np.argsort(key, kind="stable")
    key = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    identity = key[starts]
    return (
        identity // 128 // 16,
        identity // 128 % 16,
        identity % 128,
        np.add.reduceat(width[order], starts),
        np.maximum.reduceat(width[order], starts),
    )


def thresholds(hist, numerator=999, denominator=1000):
    """Inverse empirical CDF over active beats on each program."""
    n = hist.sum(axis=1)
    if np.any(n == 0):
        raise ValueError("A program received no training examples")
    return (hist.cumsum(axis=1) * denominator >= n[:, None] * numerator).argmax(axis=1)


def reference(songs, grid):
    hist = np.zeros((128, MAX_COUNT + 1), dtype=np.int64)
    n = 0
    for n, rows in enumerate(songs, 1):
        _, _, pg, counts, _ = beats(grid.packed(rows))
        np.add.at(hist, (pg, counts), 1)
        if n % 2000 == 0:
            print("Train", n, flush=True)
    return {
        "songs": n,
        "notes": int(hist.sum(0) @ np.arange(MAX_COUNT + 1)),
        "beats": int(hist.sum()),
        "beats_by_count": [row[: np.flatnonzero(row)[-1] + 1].tolist() for row in hist],
        "q99": thresholds(hist, 99, 100).tolist(),
        "q999": thresholds(hist).tolist(),
        "q9999": thresholds(hist, 9999, 10000).tolist(),
    }


def measure(reader, grid, cutoffs):
    chord = np.asarray(LAKH_Q999)
    limits = np.asarray(cutoffs)
    rows = {}
    for key, raw in reader:
        bar, beat, pg, total, peak = beats(grid.packed(raw))
        high = total > limits[pg]
        small = high & (peak <= chord[pg])
        item = {
            "beats": len(pg),
            "notes": int(total.sum()),
            "high": int(high.sum()),
            "notes_high": int(total[high].sum()),
            "small_chords": int(small.sum()),
            "only_small": bool(np.any(high) and not np.any(peak > chord[pg])),
            "extreme": int((total >= 16).sum()),
        }
        if len(total):
            i = int(total.argmax())
            item["largest"] = dict(
                zip(
                    ["bar", "beat", "program", "notes", "widest"],
                    [int(v[i]) for v in (bar, beat, pg, total, peak)],
                    strict=True,
                )
            )
        rows[str(key)] = item
    stats = {
        k: sum(item[k] for item in rows.values())
        for k in (
            "beats",
            "notes",
            "high",
            "notes_high",
            "small_chords",
            "only_small",
            "extreme",
        )
    }
    stats.update(
        songs=len(rows),
        with_high=sum(r["high"] > 0 for r in rows.values()),
        with_extreme=sum(r["extreme"] > 0 for r in rows.values()),
    )
    return {"stats": stats, "songs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument("--reference", type=Path, default=root / "beat-reference.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, nargs="+")
    parser.add_argument("folders", type=Path, nargs="*")
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as data:
        source = str(data["source_sha256"])
        vocab = json.loads(str(data["vocab"]))
        grid = Onsets(vocab)
        if not args.reference.exists():
            ref = reference(training(args.cache, data["train_lengths"]), grid)
            write(args.reference, {"version": VERSION, "corpus": source, "train": ref})
        ref = read(args.reference)
        if ref["version"] != VERSION or ref["corpus"] != source:
            raise ValueError("Training histograms have changed")
        cuts = ref["train"]["q999"]
        rows = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
        panels = {"validation": measure(enumerate(rows), grid, cuts)}
    for folder in args.folders:
        panels[str(folder)] = measure(panel(folder), grid, cuts)
    if args.rollouts:
        for key, source_rows in readers(args.rollouts, sc.ScoreCodec(vocab)).items():
            panels[key] = measure(source_rows(), grid, cuts)
    write(
        args.out, {"version": VERSION, "corpus": source, "q999": cuts, "panels": panels}
    )
    for key, item in panels.items():
        print(key, item["stats"], flush=True)


if __name__ == "__main__":
    main()
