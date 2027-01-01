"""Would we recognize the first pitched return before hearing this bar's drums?

One causal forward pass per song, two readouts with the same legal set.
We never change the previous measures or give the pitch program. The
earlier readout ends at BAR, the later one includes any percussion that
has played since then. Time and the number of input rows may both matter.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import entry
from experiments.arranger_panel import load_arranger
from experiments.colab import sha
from experiments.compare import read, write
from experiments.entry_timing import ranking
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_arranger as sa
from src import score_codec as sc

GROUPS = ("gap_drums", "active_drums", "gap", "gap_no_drums", "active")
METHODS = ("before", "after", "uniform", "drum_lag")


def queries(raw, arranger=False):
    """Both readouts forecast the same decision given a pitched track will enter."""
    meters, palette, _, roots = entry.structure(raw)
    rows = sa.headers(raw) if arranger else raw
    bars, q, gap = entry.entrances(rows)
    legal, _ = entry.choices(bars, meters, roots)
    before = np.flatnonzero(rows[:, sc.KIND] == sc.BAR)[bars] + 1
    drums = q != before
    check = rows[before[drums]]
    if (
        np.any(before > q)
        or np.any(check[:, sc.KIND] != sc.TRACK)
        or np.any(check[:, sc.A] != sc.DRUM)
    ):
        raise ValueError("Expected drums alone before the first pitched part")
    drum_lag = np.zeros_like(q)
    drum_lag[drums] = check[:, sc.B] - sc.NEW
    observed = rows[q, sc.B] - sc.NEW
    available = legal[:, :, 8:].sum((1, 2))
    if np.any((observed >= 8) & (available == 0)):
        raise ValueError("Recorded source was unavailable")
    return (
        rows,
        np.r_[before, q],
        palette,
        np.concatenate([legal, legal]),
        {
            "bars": (bars + 1).tolist(),
            "labels": (observed >= 8).tolist(),
            "after_gap": gap.tolist(),
            "drums": drums.tolist(),
            "percussion": drum_lag.tolist(),
            "drum_lag": (drum_lag >= 8).astype(float).tolist(),
            "uniform": (available / legal.sum((1, 2))).tolist(),
            "available": available.tolist(),
        },
    )


@torch.inference_mode()
def measure(model, raw, original, arranger=False):
    if hashlib.sha256(raw.tobytes()).hexdigest() != original["rows_sha256"]:
        raise ValueError("Changed validation rows")
    rows, q, pg, legal, result = queries(raw, arranger)
    if any(result[key] != original[key] for key in ("bars", "labels", "after_gap")):
        raise ValueError("Current and previous trials disagree")
    z = entry.distribution(model, rows, q, pg, legal)
    probs = np.exp(z.astype(np.float64))[:, :, 8:].sum((1, 2))
    before, after = np.split(probs, 2)
    if not np.all((probs >= 0) & (probs <= 1.000001)):
        raise ValueError("Invalid entrance probabilities")
    error = float(np.max(np.abs(after - np.asarray(original["probabilities"]))))
    null = ~np.array(result["drums"])
    if error > 2e-4 or not np.allclose(before[null], after[null], atol=2e-6, rtol=0):
        raise ValueError(f"Different control probabilities, max error {error}")
    return dict(result, error=error, before=before.tolist(), after=after.tolist())


def select(record, group):
    gap = np.asarray(record["after_gap"])
    drums = np.asarray(record["drums"])
    use = gap if group.startswith("gap") else ~gap
    if group.endswith("no_drums"):
        return use & ~drums
    if group.endswith("drums"):
        return use & drums & (np.asarray(record["available"]) > 0)
    return use


def one(record, group):
    mask = select(record, group)
    if not mask.any():
        return None
    t = np.asarray(record["bars"])[mask]
    y = np.asarray(record["labels"], dtype=bool)[mask]
    result = {"events": len(t), "y": float(y.mean()), "hits": int(y.sum())}
    for key in METHODS:
        p = np.asarray(record[key])[mask]
        result[key] = dict(
            ranking(t, p, y), mean=float(p.mean()), brier=float(np.square(p - y).mean())
        )
    return result


def summarize(records, group):
    rows = {k: row for k, r in records.items() if (row := one(r, group)) is not None}
    if not rows:
        return None
    result = {
        "songs": len(rows),
        "events": sum(r["events"] for r in rows.values()),
        "hits": sum(r["hits"] for r in rows.values()),
        "observed": float(np.mean([r["y"] for r in rows.values()])),
    }

    def values(which):
        return {k: v[which] for k, v in rows.items()}

    for key in METHODS:
        x = values(key)
        means = {}
        for f in ("mean", "brier", "auc", "matched"):
            v = [r[f] for r in x.values() if r[f] is not None]
            means[f] = float(np.mean(v)) if v else None
        result[key] = means
        if key != "after":
            result["after_minus_" + key] = {
                f: bootstrap_delta(x, values("after"), f)
                for f in ("mean", "brier", "auc", "matched")
                if key == "before" or f in ("auc", "matched")
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    old = read(args.entry)
    digest = sha(args.weights)
    arrange = old["arranger"]
    if digest != old["weights"] or old["version"] != 1:
        parser.error("Use matching entrance weights")
    if arrange:
        model, codec, run, step, _ = load_arranger(args.weights)
    else:
        model, codec, run, step = checkpoint(args.weights)
    if not run["references"] or step != old["step"] or digest != sha(args.weights):
        parser.error("Different model")
    model.to(args.device)
    wanted = {k: r for k, r in old["songs"].items() if r["ordinary"]}
    records = {}
    with np.load(args.cache, allow_pickle=False) as data:
        if codec.vocab != json.loads(str(data["vocab"])):
            raise ValueError("Different tokenization")
        scores = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    for key, record in wanted.items():
        raw = next(codec.windows(scores[int(key)], model.context))
        records[key] = measure(model, raw, record, arrange)
        if len(records) % 16 == 0:
            print(len(records), key, flush=True)
    summary = {group: summarize(records, group) for group in GROUPS}
    write(
        args.out,
        {
            "version": 1,
            "weights": digest,
            "step": step,
            "entry": sha(args.entry),
            "arranger": arrange,
            "device": args.device,
            "max_error": max(r["error"] for r in records.values()),
            "summary": summary,
            "songs": records,
        },
    )
    print(summary["gap_drums"])


if __name__ == "__main__":
    main()
