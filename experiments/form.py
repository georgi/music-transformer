"""Secondary form checks, designed to reject phase shifts in an ongoing vamp.

The primary four-bar return test is unchanged. This stricter check also asks
for a sustained, active gap whose notes, instrumentation or harmonic profile
show real contrast. Measurement windows are bounded to 32 and 64 bars.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cues import bar_sets
from experiments.metrics import analyze_panel
from song_structure import similarity


def phrase_histograms(seq):
    # Histograms use one vote per pitched onset and pitch, without durations.
    counts = np.zeros((len(seq), 12 + 129))
    for j, bar in enumerate(seq):
        for _, pg, p in bar:
            counts[j, p % 12] += 1
            counts[j, 12 + pg] += 1
    window = sum(counts[i : i + len(seq) - 3] for i in range(4))
    return window / window[:, :12].sum(1, keepdims=True).clip(min=1)


def triples(seq, scores=None):
    """Yield A B A' triples by return time, one contrast per pair."""
    if len(seq) < 12:
        return
    s = similarity(seq) if scores is None else scores
    n = len(seq) - 3
    aligned = sum(s[i : i + n, i : i + n] for i in range(4)) / 4
    active = (
        np.convolve(
            np.array(list(map(bool, seq)), dtype=int),
            np.ones(4, dtype=int),
            mode="valid",
        )
        >= 3
    )
    starts, ends = np.nonzero(
        np.triu((aligned >= 0.65) & active[:, None] & active[None, :], 8)
    )
    if not len(starts):
        return
    h = phrase_histograms(seq)

    def distance(i, j):
        diff = np.abs(h[i] - h[j])
        return max(diff[:12].sum(), diff[12:].sum()) / 2

    for a, c in sorted(
        zip(starts.tolist(), ends.tolist()), key=lambda x: (x[1], -x[0])
    ):
        # Compare each intervening bar against *every* bar of both motifs.
        # Moving the beat pattern to another phase is insufficient for contrast.
        near = np.maximum(s[a : a + 4].max(0), s[c : c + 4].max(0))
        for b in range(a + 4, c - 3):
            if not active[b] or near[b : b + 4].mean() > 0.35:
                continue
            if min(distance(a, b), distance(c, b)) >= 0.25:
                yield a, b, c
                break


def sustained(seq):
    """First qualifying A B A' triple, with zero-based offsets."""
    return next(triples(seq), None)


def describe(rows, vocab, *, complete=True):
    full_bars = max(
        0, int(np.count_nonzero(rows[:, 0] == vocab["Bar_None"])) - int(not complete)
    )
    n = min(full_bars, 64)
    seq = bar_sets(rows, vocab, n)
    # Map program IDs to small indices for the histogram calculation.
    pg = {vocab[f"Program_{i}"]: i for i in range(128)}
    seq = [{(t, pg[p], q) for t, p, q in bar} for bar in seq]
    triple = sustained(seq)
    out = {}
    for width in (32, 64):
        valid = n >= width and any(seq[:width])
        match = bool(valid and triple and triple[2] + 4 <= width)
        out[f"eligible_{width}"] = valid
        out[f"sustained_{width}"] = match
        out[f"sustained_{width}_eligible"] = match if valid else None
        out[f"active_{width}"] = sum(map(bool, seq[:width])) / width
    out["a"], out["b"], out["reprise"] = (
        [i + 1 for i in triple] if triple else [None, None, None]
    )
    return out


def evaluate(folder, vocab):
    entries = []
    for seed in json.loads((folder / "panel.json").read_text())["seeds"]:
        with np.load(folder / f"sample-{seed}.npz", allow_pickle=False) as d:
            rows = d["rows"]
        entries.append(
            (
                seed,
                describe(
                    rows,
                    vocab,
                    complete=bool(len(rows) and rows[-1, 0] == vocab["EOS_None"]),
                ),
            )
        )
    return analyze_panel(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    def save(path, report):
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(
            path,
            report["count"],
            {
                k: round(r["mean"], 3)
                for k, r in report["stats"].items()
                if k.startswith(("sustained", "active"))
            },
            flush=True,
        )

    with np.load(args.cache, allow_pickle=False) as d:
        vocab = json.loads(str(d["vocab"]))
        if args.reference:
            songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
            save(
                args.reference,
                analyze_panel(
                    (i, describe(rows, vocab)) for i, rows in enumerate(songs)
                ),
            )
    for folder in args.folders:
        save(folder / "form.json", evaluate(folder, vocab))


if __name__ == "__main__":
    main()
