"""Where does the frozen baseline spend bits on rapid instrument switches?

Run after experiments.midi_loss. Replay the 42 pairs with reduction='none'
and check every field sum against the original whole-song measurement.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np

from experiments.midi_distributions import DOCS, save_csv
from experiments.midi_loss import BASELINE, DATA, OUTPUT, SEED, selected_scores
from src import compound_codec as cc
from src import score_codec as sc
from src.score_supplement import checksum

FIELDS = ("kind", "a", "b", "velocity", "duration")
PARTS = (
    ("row_kind", sc.KIND, None),
    ("length", sc.A, sc.PLAN),
    ("meter", sc.A, sc.BAR),
    ("declared_program", sc.A, sc.DECLARE),
    ("part_program", sc.A, sc.TRACK),
    ("note_position", sc.A, sc.NOTE),
    ("new_or_lag", sc.B, sc.TRACK),
    ("pitch", sc.B, sc.NOTE),
    ("velocity", sc.VELOCITY, sc.NOTE),
    ("duration", sc.DURATION, sc.NOTE),
)


def split_losses(outputs, target):
    """Return bit totals and number of predictions by role for an unpadded window."""
    import torch.nn.functional as F

    kind = target[..., sc.KIND]
    result = np.zeros((len(PARTS), 2))
    for field, (scores, extra) in enumerate(outputs):
        if extra is not None:
            raise ValueError("This diagnostic requires the plain Score model")
        truth = target[..., field] if field == sc.KIND else target[..., field] - 1
        ignore = 0 if field == sc.KIND else -1
        loss = F.cross_entropy(
            scores.flatten(0, 1),
            truth.flatten(),
            ignore_index=ignore,
            reduction="none",
        ).reshape_as(truth)
        used = truth != ignore
        for i, (_, col, event) in enumerate(PARTS):
            if col != field:
                continue
            mask = used if event is None else used & (kind == event)
            result[i] = (
                loss[mask].double().sum().item() / math.log(2),
                mask.sum().item(),
            )
    return result


def summarize(pairs, scores):
    """The denominator for each contribution is all target rows in that song."""
    totals = np.array([[scores[r[k]] for k in ("case", "control")] for r in pairs])
    bits, count = totals[..., 0], totals[..., 1]
    n = count[:, :, 0, None]
    costs = bits / n
    rates = count / n
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(pairs), size=(4000, len(pairs)))
    for i, (role, _, _) in enumerate(PARTS):
        diff = costs[:, 0, i] - costs[:, 1, i]
        lo, hi = np.percentile(diff[sample].mean(axis=1), [2.5, 97.5])
        row = {"role": role, "pairs": len(diff)}
        for j, side in enumerate(("case", "control")):
            row[side + "_bits_per_target"] = round(float(costs[:, j, i].mean()), 6)
            row[side + "_share"] = round(float(rates[:, j, i].mean()), 6)
            # If a song has no such field, it contributes to the rate and total
            # bits but not to the conditional average surprise for that field.
            present = count[:, j, i] > 0
            row[side + "_songs"] = int(present.sum())
            row[side + "_bits_per_occurrence"] = (
                round(float((bits[present, j, i] / count[present, j, i]).mean()), 6)
                if present.any()
                else ""
            )
        row.update(
            delta=round(float(diff.mean()), 6),
            lo95=round(float(lo), 6),
            hi95=round(float(hi), 6),
            higher=int((diff > 0).sum()),
        )
        both = (count[:, :, i] > 0).all(axis=1)
        row.update(
            occurrence_pairs=int(both.sum()),
            occurrence_delta="",
            occurrence_lo95="",
            occurrence_hi95="",
            occurrence_higher="",
        )
        if both.any():
            per = bits[both, :, i] / count[both, :, i]
            gap = per[:, 0] - per[:, 1]
            ix = sample if both.all() else rng.integers(len(gap), size=(4000, len(gap)))
            lower, upper = np.percentile(gap[ix].mean(axis=1), [2.5, 97.5])
            row.update(
                occurrence_delta=round(float(gap.mean()), 6),
                occurrence_lo95=round(float(lower), 6),
                occurrence_hi95=round(float(upper), 6),
                occurrence_higher=int((gap > 0).sum()),
            )
        yield row


def probe(data, root, docs, weights, threads):
    import torch

    from experiments.score_panel import checkpoint

    meta = json.loads((root / "frozen.json").read_text())
    if checksum(weights) != meta["sha256"]:
        raise ValueError("Use the checkpoint from the matched study")
    with (root / "pairs.csv").open(newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["group"] == "rapid_patch_spread"]
    selected = {r[k] for r in pairs for k in ("case", "control")}
    if not selected:
        raise ValueError("No matching pairs")
    with (root / "frozen.csv").open(newline="") as f:
        prior = {r["digest"]: r for r in csv.DictReader(f)}
    torch.set_num_threads(threads)
    model, codec, _, _ = checkpoint(weights)
    scores = {}
    start = monotonic()
    with torch.inference_mode():
        for j, (h, ids) in enumerate(selected_scores(data, selected), 1):
            values = np.zeros((len(PARTS), 2))
            for block in codec.windows(
                cc.encode(ids, codec.vocab), model.context, references=True
            ):
                if not block[:, sc.COUNT].sum():
                    continue
                x = torch.from_numpy(block).long().unsqueeze(0)
                target = x[:, 1:]
                values += split_losses(
                    model.outputs(model.hidden(x[:, :-1]), target), target
                )
            totals = np.bincount([field for _, field, _ in PARTS], weights=values[:, 0])
            expected = [float(prior[h][f + "_bits"]) for f in FIELDS]
            if values[0, 1] != int(prior[h]["targets"]) or not np.allclose(
                totals, expected, rtol=3e-5, atol=2e-4
            ):
                raise ValueError(f"Mismatch at {h}: {totals} vs {expected}")
            scores[h] = values
            if j % 10 == 0 or j == len(selected):
                print(
                    f"{j}/{len(selected)} songs in {monotonic() - start:.1f}s",
                    flush=True,
                )
    np.savez_compressed(root / "program_loss.npz", **scores)
    docs.mkdir(parents=True, exist_ok=True)
    save_csv(docs / "program_loss.csv", summarize(pairs, scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--weights", type=Path, default=BASELINE)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    probe(args.data, args.root, args.docs, args.weights, args.threads)
