"""Separate recognizing the right moment from forecasting a return often enough.

The input comes from experiments.entry. Only ordinary validation songs enter
the evaluation. Use one scalar per condition learned on the opposite half
of songs. These cross-fitted odds offsets never enter the neural network.
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta

VERSION = 1
GROUPS = ("gap", "active")
SEED = 501223


def design(d):
    return {
        k: tuple(s[f] for f in ("bars", "after_gap", "labels", "rows_sha256"))
        for k, s in d["songs"].items()
        if s["ordinary"]
    }


def table(songs, group):
    if group not in GROUPS:
        raise ValueError("Unknown group")
    result = {}
    for key, s in songs.items():
        if not s["ordinary"]:
            continue
        t = np.asarray(s["bars"], dtype=int)
        p = np.asarray(s["probabilities"], dtype=float)
        y = np.asarray(s["labels"], dtype=bool)
        gap = np.asarray(s["after_gap"], dtype=bool)
        if (
            p.ndim != 1
            or p.shape != y.shape
            or t.shape != y.shape
            or gap.shape != y.shape
            or not np.all((p >= 0) & (p <= 1))
            or not np.all(np.diff(t) > 0)
            or not np.all((t >= 9) & (t <= 64))
        ):
            raise ValueError("Invalid entrance sequence")
        mask = gap if group == "gap" else ~gap
        if mask.any():
            result[key] = (t[mask], p[mask], y[mask])
    return result


def shift(p, amount):
    exp = np.exp(float(amount))
    return exp * p / (exp * p + (1 - p))


def estimate(points):
    """Match the training mean across songs. Keep unreachable outcomes fixed."""
    if not points:
        raise ValueError("No training songs")
    p = np.concatenate([r[1] for r in points])
    weights = np.concatenate(
        [np.full(len(r[1]), 1 / (len(points) * len(r[1]))) for r in points]
    )
    mean = np.mean([r[2].mean() for r in points])
    lo, hi = -25.0, 25.0
    if not np.dot(shift(p, lo), weights) < mean < np.dot(shift(p, hi), weights):
        raise ValueError("The training rate cannot be matched with a finite offset")
    for _ in range(60):
        b = (lo + hi) / 2
        if np.dot(shift(p, b), weights) < mean:
            lo = b
        else:
            hi = b
    return (lo + hi) / 2


def ranking(t, p, y):
    """AUC over all within-song comparisons and over same-phase local pairs."""
    positive = np.flatnonzero(y)
    negative = np.flatnonzero(~y)
    result = {"auc": None, "matched": None, "pairs": 0, "local_pairs": 0}
    if not len(positive) or not len(negative):
        return result

    def win(a, b):
        return (a > b).astype(float) + 0.5 * (a == b)

    a = win(p[positive, None], p[None, negative])
    result.update(auc=float(a.mean()), pairs=int(a.size))
    local = []
    for i in positive:
        gaps = np.abs(t[negative] - t[i])
        candidates = np.where((gaps <= 8) & (gaps % 4 == 0))[0]
        if len(candidates):
            # Ascending bar order breaks equal-distance ties toward the earlier bar.
            j = negative[candidates[gaps[candidates].argmin()]]
            local.append(win(p[i], p[j]))
    if local:
        result.update(matched=float(np.mean(local)), local_pairs=len(local))
    return result


def crossfit(entries, folds):
    offsets = []
    rows = {}
    for fold in (0, 1):
        training = [item for k, item in entries.items() if folds[k] != fold]
        b = estimate(training)
        offsets.append(b)
        for k, (t, p, y) in entries.items():
            if folds[k] != fold:
                continue
            q = shift(p, b)
            rows[k] = dict(
                ranking(t, p, y),
                fold=fold,
                events=len(y),
                hits=int(y.sum()),
                observed=float(y.mean()),
                predicted=float(p.mean()),
                adjusted=float(q.mean()),
                brier=float(np.mean((p - y) ** 2)),
                new_brier=float(np.mean((q - y) ** 2)),
            )
    return rows, offsets


def summarize(rows, offsets):
    result = {"songs": len(rows), "offsets": offsets}
    for key in ("events", "hits", "pairs", "local_pairs"):
        result[key] = sum(v[key] for v in rows.values())
    for key in ("auc", "matched"):
        eligible = {k: v for k, v in rows.items() if v[key] is not None}
        dummy = {k: {key: 0.0} for k in eligible}
        result[key] = bootstrap_delta(dummy, eligible, key)
    for key in ("observed", "predicted", "adjusted", "brier", "new_brier"):
        result[key] = float(np.mean([v[key] for v in rows.values()]))
    new = {k: {"brier": r["new_brier"]} for k, r in rows.items()}
    result["change"] = bootstrap_delta(rows, new, "brier")
    return result


def evaluate(reports, baseline):
    reference = design(reports[baseline])
    if not reference or len(reference) % 2:
        raise ValueError("Expected an even, nonempty set of validation songs")
    order = np.random.default_rng(SEED).permutation(sorted(reference))
    folds = {str(k): i % 2 for i, k in enumerate(order)}
    models = {}
    for name, d in reports.items():
        if (
            d["version"] != 1
            or design(d) != reference
            or d["step"] != reports[baseline]["step"]
        ):
            raise ValueError("Mismatched checkpoints or entrances")
        models[name] = {"weights": d["weights"], "step": d["step"]}
        for group in GROUPS:
            entries = table(d["songs"], group)
            rows, offsets = crossfit(entries, folds)
            stats = summarize(rows, offsets)
            if group == "gap":
                for field in ("observed", "predicted", "brier"):
                    if not np.isclose(
                        stats[field], d["summary"]["gap"][field], atol=1e-6, rtol=0
                    ):
                        raise ValueError("Original estimates differ")
            if name != baseline:
                first = models[baseline][group]["songs"]
                stats["versus_control"] = {
                    key: bootstrap_delta(first, rows, key)
                    for key in ("auc", "matched", "brier", "new_brier")
                }
            models[name][group] = {"summary": stats, "songs": rows}
    return {
        "version": VERSION,
        "seed": SEED,
        "folds": folds,
        "baseline": baseline,
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Baseline first")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = {p.parent.name: read(p) for p in args.reports}
    if len(records) != len(args.reports):
        parser.error("Use a separate parent folder for each model")
    result = evaluate(records, next(iter(records)))
    result["sources"] = {p.parent.name: sha(p) for p in args.reports}
    write(args.out, result)
    for name, run in result["models"].items():
        for group in GROUPS:
            print(name, group, run[group]["summary"])


if __name__ == "__main__":
    main()
