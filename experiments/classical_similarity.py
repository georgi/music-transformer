"""Exploratory four-bar recurrence in the raw paired generation trial.

The control repeats the entire match search with the bar order disrupted.
This keeps the number of earlier candidates, key and density of each phrase.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.classical_build import codec
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import songs
from experiments.classical_trial import ROOT
from experiments.openscore import sha
from src.score_motif import MIN_LAG, expected_events

WIDTH = 4
ORDERS = list(itertools.permutations(range(WIDTH)))


def chroma(packed, c):
    """Pitch-class attack counts on two half bars, normalized once per bar."""
    events, pos, meters = expected_events(packed, c)
    bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    half = 2 * pos >= np.asarray(c.limits)[meters[bars]]
    cell = (2 * bars + half) * 12 + events[:, 2] % 12
    v = np.bincount(cell, minlength=24 * len(meters)).reshape(-1, 2, 12)
    return v / np.maximum(1, np.linalg.norm(v, axis=(1, 2), keepdims=True))


def similarity(bars, *, matrix=False):
    """Return best coherent transposition, never independent shifts per bar.

    The unshuffled score uses the same candidate set and length as the null.
    Rows of the optional map are later phrases. Columns are earlier phrases.
    """
    n = len(bars)
    m = n - WIDTH + 1
    if m <= MIN_LAG:
        return None
    phrases = bars[np.arange(m)[:, None] + np.arange(WIDTH)]
    active = phrases.any(axis=(2, 3)).sum(1)
    valid = (active >= 3) & (phrases.any(axis=(1, 2)).sum(1) >= 4)
    eligible = np.tri(m, k=-MIN_LAG, dtype=bool) & valid[:, None] & valid[None, :]
    include = eligible.any(1)
    if not include.any():
        return None
    # Compute each single-bar dot product once. The phrase cosine is a sum
    # along four diagonals, divided by the product of the two phrase norms.
    gram = np.stack(
        [
            np.einsum("ihp,jhp->ij", bars, np.roll(bars, shift, axis=2))
            for shift in range(12)
        ]
    )
    norm = np.linalg.norm(phrases.reshape(m, -1), axis=1)
    denom = np.maximum(1, norm[:, None] * norm[None, :])
    maxima = []
    for order in ORDERS:
        sim = (
            sum(
                gram[:, target : target + m, source : source + m]
                for source, target in enumerate(order)
            ).max(axis=0)
            / denom
        )
        sim[~eligible] = -1
        if not maxima and matrix:
            return np.where(eligible, np.round(sim, 3), -1).tolist()
        maxima.append(sim.max(axis=1)[include].mean())
    ordered, shuffled = float(maxima[0]), float(np.mean(maxima[1:]))
    return {
        "queries": int(include.sum()),
        "ordered": ordered,
        "shuffled": shuffled,
        "gain": ordered - shuffled,
    }


def examples(panel, length, root, c):
    for r, packed in songs(TARGET, c, "validation"):
        if r["bars"] < length:
            continue
        if r["bars"] > length:
            packed = packed[: np.flatnonzero(packed[:, 0] == c.bar)[length]]
        yield "validation", r["digest"], packed
    for arm, rows in panel["pieces"].items():
        if arm == "validation":
            continue
        for r in rows:
            path = root / r["file"]
            if sha(path) != r["sha256"]:
                raise ValueError(f"Changed sample {path}")
            with np.load(path, allow_pickle=False) as data:
                yield arm, r["id"], c.decode(data["score"], partial=True)


def summarize(rows):
    usable = [v for v in rows.values() if v is not None]
    return {
        "usable": len(usable),
        "pieces": len(rows),
        **{
            field: float(np.mean([v[field] for v in usable])) if usable else None
            for field in ("ordered", "shuffled", "gain")
        },
    }


def paired_gain(base, other):
    if base.keys() != other.keys():
        raise ValueError("Mismatched seeds")
    delta = np.array(
        [
            other[k]["gain"] - a["gain"]
            for k, a in base.items()
            if a is not None and other[k] is not None
        ]
    )
    if not len(delta):
        return None
    picked = np.random.default_rng(21173).integers(len(delta), size=(20000, len(delta)))
    return {
        "pairs": len(delta),
        "difference": float(delta.mean()),
        "interval": np.quantile(delta[picked].mean(1), [0.025, 0.975]).tolist(),
    }


def evaluate(root, trial):
    if trial["corpus"] != sha(TARGET / "classical.npz"):
        raise ValueError("Different classical corpus")
    c = codec()
    report = {"corpus": trial["corpus"], "weights": trial["weights"], "panels": {}}
    for length, panel in trial["panels"].items():
        pieces = {k: {} for k in panel["pieces"]}
        for arm, key, packed in examples(panel, int(length), root, c):
            pieces[arm][key] = similarity(chroma(packed, c))
        for arm, values in pieces.items():
            if list(values) != [r["id"] for r in panel["pieces"][arm]]:
                raise ValueError("Unpaired scores")
        row = {
            "summary": {k: summarize(v) for k, v in pieces.items()},
            "pieces": pieces,
        }
        alternatives = pieces.keys() - {"baseline", "validation"}
        if alternatives:
            (candidate,) = alternatives
            row["paired"] = paired_gain(pieces["baseline"], pieces[candidate])
        report["panels"][length] = row
        print(length, {k: v["gain"] for k, v in row["summary"].items()}, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--qwen3", action="store_true")
    args = p.parse_args()
    name = "motif-baseline" if args.baseline_only else "motif-trial"
    if args.qwen3:
        name = "qwen3-trial"
    source = json.loads((args.root / f"{name}.json").read_text())
    result = evaluate(args.root, source)
    dest = args.root / f"{name}-similarity.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
