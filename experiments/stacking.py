"""Measure distinct simultaneous pitches on one MIDI program, including replays."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import write
from experiments.line_overlap import panel, training
from experiments.metrics import table

WIDTHS = (2, 4, 7, 9, 13, 17, 25)


class Onsets:
    def __init__(self, vocab):
        self.bar, self.note = vocab["Bar_None"], vocab["MASK_None"]
        self.position = table(vocab, "Position")
        self.program = table(vocab, "Program")
        self.pitch = table(vocab, "Pitch")
        self.length = np.zeros(len(vocab) + 1, dtype=int)
        for token, i in vocab.items():
            if token.startswith("TimeSig_"):
                self.length[i] = 4 * int(token.split("_")[1].split("/")[0])

    def packed(self, rows):
        # All attacks count, including those in a truncated bar. The counts
        # describe what would be heard in a render of the available music.
        bar = rows[:, 0] == self.bar
        hits = np.flatnonzero(rows[:, 0] == self.note)
        program = self.program[rows[hits, 2]]
        if (program < -1).any() or (program >= 128).any():
            raise ValueError("Unknown program")
        hits, program = hits[program >= 0], program[program >= 0]
        if not len(hits):
            return (np.empty(0, dtype=int),) * 5
        idx = bar.cumsum()[hits] - 1
        if (idx < 0).any():
            raise ValueError("Missing bar")
        length = self.length[rows[np.flatnonzero(bar)[idx] + 1, 0]]
        pos = self.position[rows[hits, 1]]
        pitch = self.pitch[rows[hits, 3]]
        if (
            (pos < 0).any()
            or (pos >= length).any()
            or (pos >= 64).any()
            or (pitch < 0).any()
            or (pitch >= 128).any()
        ):
            raise ValueError("Unknown onset or pitch")
        # The lowest 7 bits carry pitch. Sorting before grouping removes
        # duplicate attacks even across overlapping tracks of one program.
        key = ((idx * 64 + pos) * 128 + program) * 2 + (pos == length - 1)
        unique = np.unique(key * 128 + pitch) // 128
        starts = np.r_[0, np.flatnonzero(np.diff(unique)) + 1]
        groups = unique[starts]
        widths = np.diff(np.r_[starts, len(unique)])
        return (
            groups // 256 // 64 + 1,
            groups // 256 % 64,
            groups // 2 % 128,
            groups % 2,
            widths,
        )


def describe(counts):
    support = np.arange(len(counts))
    notes, attacks = int(counts @ support), int(counts.sum())
    return {
        "notes": notes,
        "onsets": attacks,
        "max": int(np.max(np.flatnonzero(counts), initial=0)),
        "at_least": {
            str(w): {
                "onsets": int(counts[w:].sum()),
                "notes": int(counts[w:] @ support[w:]),
                "note_share": float((counts[w:] @ support[w:]) / max(1, notes)),
            }
            for w in WIDTHS
        },
    }


def summarize(grid, songs):
    counts = np.zeros((128, 2, 129), dtype=np.int64)
    records = {}
    for seed, raw in songs:
        bar, pos, pg, last, widths = grid.packed(raw)
        np.add.at(counts, (pg, last, widths), 1)
        i = int(widths.argmax()) if len(widths) else None
        records[str(seed)] = {
            "onsets": len(widths),
            "notes": int(widths.sum()),
            "max": int(widths[i]) if i is not None else 0,
            "first_max": (
                [int(bar[i]), int(pos[i]), int(pg[i])] if i is not None else None
            ),
        }
    if not records:
        raise ValueError("Empty split")
    return {
        "songs": records,
        "pieces": len(records),
        "pieces_at_least": {
            str(w): sum(r["max"] >= w for r in records.values()) for w in WIDTHS
        },
        "all": describe(counts.sum((0, 1))),
        "last_slot": describe(counts.sum(0)[1]),
        "programs": {
            str(i): {
                "all": describe(c.sum(0)),
                "histogram": c.sum(0).tolist(),
                "last_slot": c[1].tolist(),
            }
            for i, c in enumerate(counts)
            if c.sum()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("folders", type=Path, nargs="*")
    args = parser.parse_args()
    panels = {}
    with np.load(args.cache, allow_pickle=False) as data:
        grid = Onsets(json.loads(str(data["vocab"])))
        source = str(data["source_sha256"])
        if args.reference:
            panels["train"] = enumerate(training(args.cache, data["train_lengths"]))
            panels["validation"] = enumerate(
                np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
            )
    panels.update({str(f): panel(f) for f in args.folders})
    if not panels:
        parser.error("Choose reference music or one or more generated panels")
    results = {}
    for key, items in panels.items():
        results[key] = r = summarize(grid, items)
        print(
            key,
            r["pieces"],
            r["pieces_at_least"],
            "max",
            r["all"]["max"],
            ">=13",
            r["all"]["at_least"]["13"],
            flush=True,
        )
    write(args.out, {"version": 1, "source": source, "panels": results})


if __name__ == "__main__":
    main()
