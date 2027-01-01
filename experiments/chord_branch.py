"""Re-sample one instrument from its first unusually wide chord.

The primary selection rule stops as soon as the program-specific training
threshold is reached. It cannot see the next note. A separate stress test
uses the original future to find the first actual burst for listening.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.chord_tail import cutoffs
from experiments.colab import sha
from experiments.compare import difference, read, write
from experiments.note_mass import songs
from experiments.score_panel import checkpoint
from experiments.stack_source import continue_part
from src import score_codec as sc
from src import score_onsets as so
from src.score_sampling import Policy

SEEDS = range(925101, 925117)
ARMS = {"plain": Policy(), "tail": Policy(chord_tail="lakh")}


def select(raw, burst=False):
    """Return a prefix length, never crossing an instrument, bar or tick."""
    note = np.flatnonzero((raw[:, sc.KIND] == sc.NOTE) & (raw[:, sc.PROGRAM] > sc.DRUM))
    if not len(note):
        return None
    change = (np.diff(note) != 1) | (np.diff(raw[note, sc.A]) != 0)
    starts = np.r_[0, np.flatnonzero(change) + 1]
    widths = np.diff(np.r_[starts, len(note)])
    cutoff = np.asarray(so.LAKH_Q999)[raw[note[starts], sc.PROGRAM] - 2]
    ok = np.flatnonzero(widths >= (13 if burst else cutoff))
    if len(ok):
        k = ok[0]
        return int(note[starts[k]] + cutoff[k])
    return None


def describe(notes, tick, cutoff):
    """Statistics conditional on the fixed pitches up to the training limit."""
    same = sum(row[sc.A] == tick for row in notes)
    later = [int(row[sc.A]) for row in notes if row[sc.A] > tick]
    sizes = np.bincount(later)
    return {
        "width": int(cutoff + same),
        "burst": int(max(cutoff + same, sizes.max(initial=0)) >= 13),
        "later_notes": len(later),
        "later_attacks": int(np.count_nonzero(sizes)),
        "notes": len(notes) + cutoff,
    }


def branch(model, codec, raw, stop, seeds=SEEDS, batch=8):
    prefix = raw[:stop]
    if so.excess_width(prefix) != 0 or prefix[-1, sc.KIND] != sc.NOTE:
        raise ValueError("Expected a prefix ending at the program cutoff")
    last = raw[stop - 1]
    pg = int(last[sc.PROGRAM]) - 2
    width = so.LAKH_Q999[pg]
    tick = int(last[sc.A])
    result = {
        "stop": stop,
        "program": pg,
        "bar": int(last[sc.MEASURE]),
        "tick": tick - 1,
        "cutoff": width,
        "arms": {},
    }
    for arm, policy in ARMS.items():
        draws = continue_part(model, codec, prefix, policy, seeds, batch, full=True)
        stats = [describe(g, tick, width) for g in draws]
        result["arms"][arm] = {
            "mean": {k: float(np.mean([row[k] for row in stats])) for k in stats[0]},
            "takes": [[[int(n) for n in r[1:5]] for r in group] for group in draws],
        }
    p, t = result["arms"].values()
    result["changed"] = float(
        np.mean([a != b for a, b in zip(p["takes"], t["takes"], strict=True)])
    )
    return result


def summarize(trials):
    if not trials:
        return None
    a, b = [{s: r["arms"][k]["mean"] for s, r in trials.items()} for k in ARMS]
    return {
        "songs": len(trials),
        "changed": float(np.mean([v["changed"] for v in trials.values()])),
        "measures": {
            k: {
                "plain": float(np.mean([x[k] for x in a.values()])),
                "tail": float(np.mean([x[k] for x in b.values()])),
                "paired": difference(a, b, k),
            }
            for k in next(iter(a.values()))
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    p.add_argument("--root", type=Path, default=root / "scale")
    p.add_argument("--generated", type=Path)
    p.add_argument("--reference", type=Path, default=root / "stack-reference.json")
    p.add_argument("--cache", type=Path, default=root / "compound.npz")
    p.add_argument("--overlap", type=Path, default=root / "validation-overlap.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    weights = args.root / "best.pt"
    model, codec, run, step = checkpoint(weights)
    source = read(args.reference)
    if (
        cutoffs(source["panels"]["train"]) != so.LAKH_Q999
        or source["source"] != run["digest"]
    ):
        p.error("Training corpus or program cutoffs differ")
    with np.load(args.cache, allow_pickle=False) as data:
        if str(data["source_sha256"]) != run["digest"]:
            p.error("Different score cache")
    folder = args.generated or args.root / "development"
    if Policy(**read(folder / "panel.json")["policy"]) != ARMS["plain"]:
        p.error("Use a plain development panel")
    labels = {"recorded": {}, "generated": {}, "stress": {}}
    out = {
        "weights": sha(weights),
        "step": step,
        "panel": sha(folder / "panel.json"),
        "seeds": list(SEEDS),
        "trials": labels,
    }
    # One prefix per song. Only the first window can be primed from BOS.
    for split, key, pieces in songs(
        args.root, args.cache, args.overlap, codec, 128, folder
    ):
        raw = pieces[0]
        by_stop = {}
        for label in [split, "stress"] if split == "generated" else [split]:
            stop = select(raw, label == "stress")
            if stop is None or stop >= model.context:
                continue
            if stop not in by_stop:
                by_stop[stop] = branch(model, codec, raw, stop)
            labels[label][key] = by_stop[stop]
            print(label, key, stop, by_stop[stop]["changed"], flush=True)
    out["summary"] = {k: summarize(v) for k, v in labels.items()}
    write(args.root / "chord-branch.json", out)
    for k, v in out["summary"].items():
        print(k, v)


if __name__ == "__main__":
    main()
