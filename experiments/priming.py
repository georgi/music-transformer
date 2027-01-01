"""Can the model continue its own earlier theme if given one bar of it?

Reuse an existing unprompted generation up to bar 20. Compare the original
next bar, one bar from a different earlier phrase, and the bar that starts
the target phrase. Never score a supplied note. Free continuations start
from the same fresh PRNG seed, independent of the original generation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.cues import bar_sets, overlap
from experiments.metrics import bootstrap_delta
from experiments.panel import register
from experiments.policies import sampler_adjustment


def prompts(rows, vocab, width=1, *, start=5, other=13, end=21, span=4):
    if (
        width <= 0
        or not 1 <= start < other < end
        or width + span > min(other - start, end - other)
    ):
        raise ValueError("Use separated, nonoverlapping sources")
    markers = np.flatnonzero(rows[:, 0] == vocab["Bar_None"])
    if len(markers) < end + width:
        return
    seq = bar_sets(rows, vocab, end + width)
    for k in (start, other):
        if not any(seq[k - 1 : k - 1 + width]):
            return
        if sum(map(bool, seq[k - 1 + width : k - 1 + width + span])) < span - 1:
            return

    def passage(k):
        a = k - 1 + width
        return seq[a : a + span]

    ref = passage(start)
    control = passage(other)
    for name, i in [("continue", end), ("unrelated", other), ("target", start)]:
        data = np.vstack(
            (rows[: markers[end - 1]], rows[markers[i - 1] : markers[i - 1 + width]])
        )
        yield name, data, ref, control


def score(rows, ref, control, vocab):
    seq = bar_sets(rows, vocab, len(ref))

    def compare(other):
        return float(np.mean([overlap(a, b) for a, b in zip(seq, other, strict=True)]))

    similarity = compare(ref)
    alternative = compare(control)
    return {
        "similarity": similarity,
        "other": alternative,
        "specificity": similarity - alternative,
        "success": similarity >= 0.65,
        "active": sum(map(bool, seq)),
        "reference_similarity": float(
            np.mean([overlap(a, b) for a, b in zip(ref, control, strict=True)])
        ),
    }


def summarize(trials):
    modes = ["continue", "unrelated", "target"]
    arms = {mode: {k: x[mode] for k, x in trials.items()} for mode in modes}
    metrics = list(next(iter(arms["target"].values())))
    return {
        "n": len(trials),
        "mean": {
            k: {m: float(np.mean([d[m] for d in v.values()])) for m in metrics}
            for k, v in arms.items()
        },
        "change": {
            k: {m: bootstrap_delta(arms[k], arms["target"], m) for m in metrics}
            for k in modes[:2]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument("--control", type=Path, default=Path("data/research/v2/ramp"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    info = json.loads((args.control / "panel.json").read_text())
    if sha(args.weights) != info["weights_sha256"] or "focus" in info:
        raise ValueError("Use matching unsteered generations")
    policy = info["policy"].copy()
    prior = info.get("adjustment", {})
    seeds = info["seeds"]
    register(
        args.out,
        {
            **info,
            "control": str(args.control),
            "forced_bars": args.width,
            "intervention_code": sha(Path(__file__)),
            "model_code": sha(Path("src/compound_model.py")),
        },
    )
    trials = {}
    for seed in seeds:
        with np.load(args.control / f"sample-{seed}.npz") as d:
            rows = d["rows"]
        cases = list(prompts(rows, vocab, args.width))
        if not cases or max(len(t[1]) for t in cases) + 128 > model.context:
            continue
        runs = {}
        path = args.out / f"continuations-{seed}.npz"
        if path.exists():
            with np.load(path) as d:
                runs = {k: d[k] for k in d.files}
        measures = {}
        for name, prefix, ref, control in cases:
            if name not in runs:
                with sampler_adjustment(model, **prior):
                    result = model.generate(
                        seed=seed + 320000, history=prefix, new_bars=4, **policy
                    )
                runs[name] = np.asarray(result, dtype=np.int16)
            np.testing.assert_array_equal(runs[name][: len(prefix)], prefix)
            measures[name] = score(runs[name][len(prefix) :], ref, control, vocab)
        np.savez_compressed(path, **runs)
        trials[seed] = measures
        print(
            seed,
            len(trials),
            [round(x["similarity"], 3) for x in measures.values()],
            flush=True,
        )
    if not trials:
        raise ValueError("No matching prompts")
    summary = summarize(trials)
    (args.out / "priming.json").write_text(
        json.dumps({"summary": summary, "songs": trials}, indent=2, allow_nan=False)
    )
    print(summary["n"], summary["mean"])
    print("vs other phrase", summary["change"]["unrelated"]["similarity"])


if __name__ == "__main__":
    main()
