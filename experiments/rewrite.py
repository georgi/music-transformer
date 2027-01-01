"""Are planned repeats audible after removing the instruction to repeat?

Choose the first four-bar group after the first four bars where at least
three plan lines refer one to four bars back. Choose using the plan alone.
In each version, compare the sounding result to the original source bars
at those specified distances. Also measure similarity to the unedited
performance of the same four bars. Resample whole songs in the intervals.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.cues import bar_sets, overlap
from experiments.metrics import bootstrap_delta
from experiments.outline_branch import TAKES, trial
from experiments.score_panel import checkpoint, verify_sample
from src import outline as ol
from src import score_codec as sc
from src.score_sampling import Policy


def selection(raw):
    lag = raw[raw[:, sc.KIND] == ol.OUTLINE, sc.A] - sc.NEW
    for i in range(4, min(len(lag), 64) - 3):
        group = lag[i : i + 4]
        if int(((group > 0) & (group <= 4)).sum()) >= 3:
            return i + 1, group.tolist()
    return None


def inspect(raw, codec, start, lags, baseline=None):
    i = start - 1
    current = bar_sets(codec.decode(raw, partial=True), codec.vocab, i + 4)
    if baseline is None:
        baseline = current
    sources = [(i + j, i + j - lag) for j, lag in enumerate(lags) if 0 < lag <= 4]
    choices = raw[
        (raw[:, sc.KIND] == sc.TRACK)
        & (raw[:, sc.MEASURE] >= start)
        & (raw[:, sc.A] != sc.DRUM)
    ]
    before = {(j, *v) for j in range(i, i + 4) for v in baseline[j]}
    after = {(j, *v) for j in range(i, i + 4) for v in current[j]}
    same = set(before) == set(after)
    return current, {
        "references": int(np.sum(choices[:, sc.B] > sc.NEW)),
        "written": int(np.sum(choices[:, sc.B] == sc.NEW)),
        "attacks": len(after),
        "source": float(
            np.mean([overlap(baseline[a], current[b]) for b, a in sources])
        ),
        "within": float(np.mean([overlap(current[a], current[b]) for b, a in sources])),
        "match": overlap(before, after) if before or after else None,
        "identical": same if before or after else None,
    }


def summarize(trials):
    results = {}
    base = {k: v["original"] for k, v in trials.items()}
    for mode in TAKES:
        curr = {k: v[mode] for k, v in trials.items()}
        results[mode] = {}
        for key in next(iter(base.values())):
            valid = [v[key] for v in curr.values() if v[key] is not None]
            results[mode][key] = {
                "mean": float(np.mean(valid)) if valid else None,
                "n": len(valid),
                "change": bootstrap_delta(base, curr, key),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=1)
    args = parser.parse_args()
    cfg = read(args.panel / "panel.json")
    torch.set_num_threads(cfg["threads"])
    model, codec, _, step = checkpoint(args.weights)
    if not model.outline or sha(args.weights) != cfg["weights_sha256"]:
        parser.error("Choose the matching outline model")
    policy = Policy(**cfg["policy"])
    if policy.needs_history:
        parser.error("Evaluate raw decoding without additional reference incentives")
    trials = {}
    skipped = {}
    for seed in cfg["seeds"]:
        source = args.panel / f"sample-{seed}"
        verify_sample(source, seed)
        with np.load(source.with_suffix(".score.npz")) as data:
            raw = data["score"]
        pick = selection(raw)
        if pick is None:
            skipped[seed] = "no local return planned"
            continue
        start, lags = pick
        n = int((raw[:, sc.KIND] == sc.BAR).sum()) - int(
            raw[-1, sc.KIND] not in (sc.EOS, sc.MORE)
        )
        if start + 3 > n:
            skipped[seed] = "truncated original passage"
            continue
        record = {"bar": start, "plan": lags}
        baseline = None
        for mode, generated, _, _ in trial(
            model, codec, raw, seed, policy, start, start + 3, layer=args.layer
        ):
            performance, record[mode] = inspect(generated, codec, start, lags, baseline)
            if baseline is None:
                baseline = performance
        trials[seed] = record
        print(seed, start, *(record[k]["match"] for k in TAKES), flush=True)
    if not trials:
        parser.error("No eligible songs")
    stats = summarize(trials)
    write(
        args.out,
        {
            "step": step,
            "weights": cfg["weights_sha256"],
            "layer": args.layer,
            "panel": sha(args.panel / "panel.json"),
            "skipped": skipped,
            "songs": trials,
            "summary": stats,
        },
    )
    for mode, summ in stats.items():
        print(
            mode,
            {
                k: round(v["mean"], 4) if v["mean"] is not None else None
                for k, v in summ.items()
            },
        )


if __name__ == "__main__":
    main()
