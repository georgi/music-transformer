"""Frozen Lakh Clean baseline on matched, untrained Lakh Full arrangements.

This comparison describes predictability, not listening quality or the causal
effect of filtering a training set. It never uses the evaluation partitions.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np

from experiments.midi_audit import DATA, OUTPUT
from experiments.midi_distributions import DOCS, save_csv
from experiments.midi_report import flags
from src import compound_codec as cc
from src import score_codec as sc
from src.score_supplement import checksum, flat_songs

BASELINE = DATA / "research/score/best.pt"
SEED = 92617
GROUPS = (
    "rapid_patch_spread",
    "timing_mergers",
    "attribute_conflicts",
    "pitch_loss",
    "zero_volume",
    "unmatched_attacks",
    "long_gap",
)


def pairs(d, limit=64):
    """Match without replacement within each comparison. Never inspect loss here."""
    review = flags(d)
    source = (d["source"] == "lmd-full") & (d["status"] == "ok")
    pool = source & ~review["any_review"] & (d["program_events"] < 100)
    groups = {
        "messages_no_switch": (d["program_events"] >= 100) & (d["played_changes"] == 0),
        **{name: review[name] for name in GROUPS},
    }
    ln, lb = np.log(d["notes"]), np.log(d["bars"])
    drum = d["drum_share"]
    rng = np.random.default_rng(SEED)
    for name, cases in groups.items():
        available = pool.copy()
        if name == "messages_no_switch":
            available &= d["played_changes"] == 0
        chosen = rng.permutation(np.flatnonzero(cases & source))[:limit]
        for i in chosen:
            dn = np.abs(ln - ln[i]) / np.log(1.25)
            db = np.abs(lb - lb[i]) / np.log(1.25)
            dr = np.abs(drum - drum[i]) / 0.10
            ok = available & (dn <= 1) & (db <= 1) & (dr <= 1)
            if not ok.any():
                continue
            j = int(np.argmin(np.where(ok, dn * dn + db * db + dr * dr, np.inf)))
            available[j] = False
            yield {
                "group": name,
                "case": str(d["digest"][i]),
                "control": str(d["digest"][j]),
                "drawn": len(chosen),
                "note_ratio": float(d["notes"][i] / d["notes"][j]),
                "bar_ratio": float(d["bars"][i] / d["bars"][j]),
                "drum_diff": float(drum[i] - drum[j]),
            }


def selected_scores(data, selected):
    folder = data / "training/wide"
    path = folder / "train.npz"
    with np.load(path, allow_pickle=False) as z:
        lengths = z["train_lengths"]
    pending = set(selected)
    with (folder / "manifest.jsonl").open() as f:
        for line, ids in zip(f, flat_songs(path, lengths), strict=True):
            r = json.loads(line)
            h = r["digest"]
            if h in pending:
                if r["source"] != "lmd-full" or hashlib.sha256(ids).hexdigest() != h:
                    raise ValueError(f"Wrong scoring input {h}")
                pending.remove(h)
                yield h, ids
    if pending:
        raise ValueError("Selected scoring files missing from the training supplement")


def score(data, root, d, pairings, weights, threads):
    import torch

    from experiments.score_panel import checkpoint

    torch.set_num_threads(threads)
    model, codec, run, step = checkpoint(weights)
    if (
        run.get("supplement")
        or not run["references"]
        or type(codec) is not sc.ScoreCodec
        or model.vertical
    ):
        raise ValueError("Use the plain Lakh Clean reference baseline")
    with np.load(data / "lakh.npz", allow_pickle=False) as z:
        if codec.vocab != json.loads(str(z["vocab"])):
            raise ValueError("Mismatched tokenizer")
    check = {
        h: (n, t) for h, n, t in zip(d["digest"], d["notes"], d["targets"], strict=True)
    }
    selected = {p[k] for p in pairings for k in ("case", "control")}
    start = monotonic()
    path = root / "frozen.csv.part"
    with torch.inference_mode(), path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "digest",
                "bits",
                "notes",
                "targets",
                "kind_bits",
                "a_bits",
                "b_bits",
                "velocity_bits",
                "duration_bits",
            ]
        )
        for i, (h, ids) in enumerate(selected_scores(data, selected), 1):
            blocks = codec.windows(
                cc.encode(ids, codec.vocab), model.context, references=True
            )
            losses = np.zeros(5)
            notes = targets = 0
            for block in blocks:
                n = int(block[:, sc.COUNT].sum())
                if not n:
                    continue
                x = torch.from_numpy(block).long().unsqueeze(0)
                hidden = model.hidden(x[:, :-1])
                losses += torch.stack(
                    list(model.losses(hidden, x[:, 1:]))
                ).double().numpy() / math.log(2)
                notes += n
                targets += len(block) - 1
            if (notes, targets) != check[h] or not np.isfinite(losses).all():
                raise ValueError(f"Frozen scoring and training archive disagree at {h}")
            writer.writerow([h, losses.sum(), notes, targets, *losses])
            if i % 50 == 0 or i == len(selected):
                f.flush()
                print(
                    f"{i}/{len(selected)} frozen scores | {monotonic() - start:.1f}s",
                    flush=True,
                )
    path.replace(root / "frozen.csv")
    meta = {
        "step": step,
        "sha256": checksum(weights),
        "run": run,
        "seed": SEED,
        "files": len(selected),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (root / "frozen.json").write_text(json.dumps(meta, indent=2) + "\n")


def comparisons(pairings, scores):
    rng = np.random.default_rng(SEED)
    for group in dict.fromkeys(p["group"] for p in pairings):
        pairs_here = [p for p in pairings if p["group"] == group]
        n = len(pairs_here)
        record = {"group": group, "drawn": pairs_here[0]["drawn"], "matched": n}
        indices = rng.integers(n, size=(4000, n))
        bits, notes, targets = np.array(
            [
                [[scores[p[k]][field] for k in ("case", "control")] for p in pairs_here]
                for field in ("bits", "notes", "targets")
            ],
            dtype=np.float64,
        )
        for name, val in [("bpn", bits / notes), ("bpt", bits / targets)]:
            diff = val[:, 0] - val[:, 1]
            lo, hi = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
            record.update(
                {
                    name + "_case": round(float(val[:, 0].mean()), 5),
                    name + "_control": round(float(val[:, 1].mean()), 5),
                    name + "_delta": round(float(diff.mean()), 5),
                    name + "_lo95": round(float(lo), 5),
                    name + "_hi95": round(float(hi), 5),
                    name + "_higher": int((diff > 0).sum()),
                }
            )
        # Split the difference in a product at the midpoint of each pair.
        # This is an exact accounting identity before rounding, not a causal model.
        density, cost = targets / notes, bits / targets
        for name, a, b in (("density", density, cost), ("cost", cost, density)):
            part = (a[:, 0] - a[:, 1]) * b.mean(axis=1)
            record[f"bpn_from_{name}"] = round(float(part.mean()), 5)
        yield record


def evaluate(data, root, docs, weights, threads, limit):
    with np.load(root / "train_metrics.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z}
    matched = list(pairs(d, limit))
    save_csv(root / "pairs.csv", matched)
    print("Paired comparisons", len(matched), flush=True)
    score(data, root, d, matched, weights, threads)
    with (root / "frozen.csv").open(newline="") as f:
        scores = {r["digest"]: r for r in csv.DictReader(f)}
    docs.mkdir(parents=True, exist_ok=True)
    save_csv(docs / "matched_loss.csv", comparisons(matched, scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--weights", type=Path, default=BASELINE)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    evaluate(args.data, args.root, args.docs, args.weights, args.threads, args.limit)
