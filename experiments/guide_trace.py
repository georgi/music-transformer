"""Trace the effect of one redirected outline instruction through the transformer.

The two trajectories have exactly the same notes, instrument and legal
lag choices. Each patch restores a component at the last query only.
All earlier key/value entries and all direct output paths remain on the
redirected run, except for explicit controls. Select components on the
first half of eligible songs and report on the second half.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.colab import sha
from experiments.compare import write
from experiments.countdown import variants
from experiments.guide_intervention import candidates
from experiments.metrics import bootstrap_delta
from experiments.part_intervention import examples
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src.score_binding import destinations
from src.score_pointer import sources


def readout(model, h, targets, bank, trial):
    """Apply the reference head while keeping output memory on the edited path."""
    y = targets[0, -1]
    state = model.project(h)
    for i, t in enumerate(model._ids(y)[:2]):
        state, logits = model.attribute_step(state, i, t.expand(len(h)))
    lane = torch.ones(len(h), device=h.device, dtype=torch.long)
    lane[0] = 0
    last = targets.size(1) - 1
    if model.pointer:
        starts, ends, candidates_ = sources(targets)
        keys = model.pointer.key(bank[0].flatten(0, 1)[ends])
        lookup = candidates_[starts % targets.size(1) == last]
        prior = F.pad(keys, (0, 0, 1, 0))[lookup]
        logits = logits + model.pointer.match(state, prior[lane])
    if model.binding:
        starts, lags = destinations(targets)
        lag = lags[starts % targets.size(1) == last]
        lane[-1] = 0
        logits = model.binding.combine(logits, state, lag[lane])
    if model.profile:
        # Both plans share the same rates and earlier played notes.
        bias = model.profile(torch.zeros_like(logits[:1]), targets[:1], last=True)
        logits = logits + bias
    choices = trial["legal"]
    p = logits[:, choices].float().softmax(-1)
    return p[:, choices.index(trial["lag"])] - p[:, choices.index(trial["other"])]


@torch.inference_mode()
def measure(model, raw, trial):
    if not model.outline or model.training:
        raise ValueError("Choose an evaluated outline model")
    q, j = trial["query"], trial["guide"]
    x = torch.tensor(raw[: q + 1], dtype=torch.long).repeat(2, 1, 1)
    x[1, j, sc.A] = sc.NEW + trial["other"]
    onset = int(torch.where(x[0, :, sc.KIND] == sc.BAR)[0][-1])
    attention = {}

    def record(layer, weights):
        # Descriptive, not used to select the winning component.
        masses = torch.stack([weights[:2, :, j], weights[:2, :, onset:].sum(-1)], -1)
        for i, pair in enumerate(masses.transpose(0, 1).tolist()):
            attention[f"{layer + 1}.{i + 1}"] = pair

    bank = []
    h, keys, error = variants(
        model, x[:, :-1], record=record, prefix=bank.append if model.pointer else None
    )
    names = ["original", "redirect", *keys[2:], "hidden"]
    states = [h, h[:1]]
    if model.binding:
        names.append("destination")
        states.append(h[1:2])
    margins = readout(model, torch.cat(states), x[:, 1:], bank, trial)
    return {
        **trial,
        "margin": dict(zip(names, margins.tolist(), strict=True)),
        "attention": attention,
        "max_error": error,
    }


def summarize(trials):
    ids = list(trials)
    split = len(ids) // 2
    if not split:
        raise ValueError("Expected separate discovery and evaluation songs")
    a, b = ids[:split], ids[split:]
    keys = list(trials[ids[0]]["margin"])

    def mean(group, k):
        return float(np.mean([trials[s]["margin"][k] for s in group]))

    def subset(group, k):
        return {s: {"value": trials[s]["margin"][k]} for s in group}

    def best(options):
        return max(options, key=lambda k: mean(a, k))

    heads = trials[ids[0]]["attention"]
    head = best(heads)
    mlp = best(k for k in keys if k.endswith(":mlp"))
    top = best([head, mlp])
    controls = ["original", "redirect", "hidden", "query", head, mlp]
    if "destination" in keys:
        controls.append("destination")
    return {
        "selected": top,
        "head": head,
        "mlp": mlp,
        "discovery": len(a),
        "evaluation": len(b),
        "max_error": max(t["max_error"] for t in trials.values()),
        "validation": {
            k: {
                "mean": mean(b, k),
                "recovery": bootstrap_delta(
                    subset(b, "redirect"), subset(b, k), "value"
                ),
            }
            for k in controls
        },
        "screen": {k: mean(a, k) - mean(a, "redirect") for k in keys},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.outline or not run["references"] or sha(args.weights) != digest:
        parser.error("Choose a stable outline checkpoint with references")
    trials = {}
    for song, raw, trial in examples(
        args.cache, codec, args.overlap, model.context, args.count, find=candidates
    ):
        trials[song] = measure(model, raw, trial)
        if len(trials) % 16 == 0:
            print(len(trials), song, flush=True)
    summary = summarize(trials)
    write(
        args.out, {"weights": digest, "step": step, "songs": trials, "summary": summary}
    )
    print(summary["selected"], summary["max_error"])
    for k, v in summary["validation"].items():
        print(k, round(v["mean"], 4), v["recovery"])


if __name__ == "__main__":
    main()
