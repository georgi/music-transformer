"""Match actual returns to non-returns in other songs at the same bar.

Each positive entrance contributes a mean over all admissible negative
controls. Each song contributes a mean over its positive entrances. Resample
whole songs, using the same multiplicities for positives and controls.
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.colab import sha
from experiments.compare import read, write

VERSION = 1
CONTROL = "uniform"
FIELDS = ("bars", "labels", "after_gap", "drums", "available", "percussion", CONTROL)


def combine(reports):
    base = next(iter(reports.values()))
    design = {k: {f: r[f] for f in FIELDS} for k, r in base["songs"].items()}
    output = []
    names = []
    for arm, report in reports.items():
        current = {k: {f: r[f] for f in FIELDS} for k, r in report["songs"].items()}
        if (
            report["version"] != 1
            or current != design
            or report["step"] != base["step"]
        ):
            raise ValueError("Different tasks or examples")
        names.extend([arm + "_before", arm + "_after"])
    for sid, k in enumerate(sorted(design)):
        info = base["songs"][k]
        for j, t in enumerate(info["bars"]):
            if not (info["drums"][j] and info["after_gap"][j] and info["available"][j]):
                continue
            row = [
                sid,
                t,
                int(info["labels"][j]),
                info[CONTROL][j],
                info["drum_lag"][j],
            ]
            row.extend(
                report["songs"][k][f][j]
                for report in reports.values()
                for f in ("before", "after")
            )
            output.append(row)
    data = np.asarray(output, dtype=float)
    if (
        not len(data)
        or not np.isfinite(data).all()
        or np.any((data[:, 3:] < 0) | (data[:, 3:] > 1.000001))
    ):
        raise ValueError("Invalid pair data")
    return data, [CONTROL, "drum_lag", *names], sorted(design)


def pairs(data, width):
    ids = np.flatnonzero(data[:, 2] == 1)
    negatives = np.flatnonzero(data[:, 2] == 0)
    cases = []
    for i in ids:
        ok = (data[negatives, 0] != data[i, 0]) & (data[negatives, 1] == data[i, 1])
        ok &= np.abs(data[negatives, 3] - data[i, 3]) <= width + 1e-12
        if ok.any():
            cases.append((i, negatives[ok]))
    return cases


def estimate(data, cases, counts):
    """Vectorize replicas. A control can support more than one case."""
    if not cases:
        raise ValueError("No matching controls")
    size = len(counts)
    grouped = {}
    for i, control in cases:
        grouped.setdefault(int(data[i, 0]), []).append((i, control))
    numerator = np.zeros((size, data.shape[1] - 3))
    denominator = np.zeros(size)
    for song, group in grouped.items():
        total = np.zeros_like(numerator)
        n = np.zeros(size)
        for i, controls in group:
            ids = data[controls, 0].astype(int)
            weights = counts[:, ids]
            count = weights.sum(1)
            diff = data[i, 3:] - data[controls, 3:]
            wins = (diff > 0) + 0.5 * (diff == 0)
            total += (weights @ wins) / np.maximum(1, count)[:, None]
            n += count > 0
        w = counts[:, song] * (n > 0)
        numerator += total * (w / np.maximum(n, 1))[:, None]
        denominator += w
    return numerator[denominator > 0] / denominator[denominator > 0, None]


def report(data, names, songs, arms, *, width=0.05, resamples=5000, seed=351433):
    if not 0 <= width <= 1:
        raise ValueError("Invalid matching tolerance")
    selected = pairs(data, width)
    n = len(songs)
    frequencies = np.random.default_rng(seed).multinomial(
        n, np.full(n, 1 / n), size=resamples
    )
    estimates = estimate(data, selected, np.vstack([np.ones(n), frequencies]))
    if len(estimates) < resamples * 0.95:
        raise ValueError("Too few independent data to bootstrap")
    values = {k: estimates[:, j] for j, k in enumerate(names)}

    def interval(x):
        lo, hi = np.quantile(x[1:], [0.025, 0.975])
        return {"mean": float(x[0]), "low": float(lo), "high": float(hi)}

    summary = {k: interval(v) for k, v in values.items()}
    for arm in arms:
        current = values[arm + "_after"]
        for key in [arm + "_before", CONTROL, "drum_lag", arms[0] + "_after"]:
            if key != arm + "_after":
                summary[arm + "_after_minus_" + key] = interval(current - values[key])
    return {
        "tolerance": width,
        "resamples": len(estimates) - 1,
        "seed": seed,
        "eligible_positives": int(data[:, 2].sum()),
        "cases": len(selected),
        "case_songs": len({data[i, 0] for i, _ in selected}),
        "control_songs": len({data[j, 0] for _, grp in selected for j in grp}),
        "pairs": sum(len(grp) for _, grp in selected),
        "summary": summary,
        "matches": [
            [
                songs[int(data[i, 0])],
                int(data[i, 1]),
                [songs[int(data[j, 0])] for j in grp],
            ]
            for i, grp in selected
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = {p.parent.name: read(p) for p in args.reports}
    if len(reports) != len(args.reports):
        parser.error("Use a separate parent folder per model")
    inputs = combine(reports)
    result = {
        "version": VERSION,
        "sources": {p.parent.name: sha(p) for p in args.reports},
    }
    for width, key in ((0.05, "matched"), (1.0, "same_bar"), (0.02, "narrow")):
        r = report(*inputs, list(reports), width=width)
        result[key] = r
        print(key, r["cases"], r["case_songs"], r["pairs"], flush=True)
    write(args.out, result)


if __name__ == "__main__":
    main()
