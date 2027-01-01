"""Separate the direct use of an old note from the cost of learning a new player."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import write
from experiments.part_intervention import examples
from experiments.score_panel import checkpoint, verify
from src import outline as ol
from src import score_codec as sc
from src import score_echo as se

FIELDS = ("onset", "pitch", "velocity", "duration")
ARMS = ("binding", "removed", "echo")


def forward(model, hidden, target):
    results = []
    for i, (scores, extra) in enumerate(model.outputs(hidden, target)):
        if extra is not None:
            raise ValueError("Unexpected additional field cost")
        y = target[0, :, i]
        index = y - int(i != sc.KIND)
        p = scores[0].float().log_softmax(-1)
        bits = -p.gather(1, index.clamp_min(0)[:, None])[:, 0] / math.log(2)
        results.append((bits.masked_fill(y == 0, 0), p))
    return results


@torch.inference_mode()
def measure(control, model, raw):
    """Keep feedback and all earlier fields fixed, including the outline."""
    x = torch.as_tensor(raw, dtype=torch.long)[None]
    target = x[:, 1:]
    h = model.hidden(x[:, :-1])
    with model.echo.register_forward_hook(lambda m, args, out: args[0]):
        removed = forward(model, h, target)
    results = {
        "binding": forward(control, control.hidden(x[:, :-1]), target),
        "removed": removed,
        "echo": forward(model, h, target),
    }
    idx, hints = se.suggestions(target)
    plan = target[0, target[0, :, sc.KIND] == ol.OUTLINE, sc.A] - sc.NEW
    lag = plan[target[0, idx, sc.MEASURE] - 1]
    n = int(target[..., sc.COUNT].sum())
    if not n:
        raise ValueError("Empty score")
    total = {
        arm: sum(float(bits.double().sum()) for bits, p in scores)
        for arm, scores in results.items()
    }
    fields = {}
    for j, key in enumerate(FIELDS, 1):
        suggestions = hints[:, j - 1]
        offered = suggestions > 0
        if (offered & (lag <= 0)).any():
            raise ValueError("An unplanned hint was offered")
        for zone, mask in (("near", lag < 8), ("far", lag >= 8)):
            keep = mask & offered
            row = idx[keep]
            hint = suggestions[keep]
            stats = {"n": len(row), "matched": int((target[0, row, j] == hint).sum())}
            for name, data in results.items():
                bits, p = data[j]
                stats[name] = float(bits[row].double().sum())
                stats["p_" + name] = float(p[row, hint - 1].double().exp().sum())
            fields[zone + "_" + key] = stats
    hinted = {arm: sum(r[arm] for r in fields.values()) for arm in ARMS}
    rest = {arm: total[arm] - hinted[arm] for arm in ARMS}
    if not math.isclose(rest["echo"], rest["removed"], abs_tol=1e-6):
        raise ValueError("Removing the echo changed unrelated field costs")
    return {
        "notes": n,
        "total": total,
        "hinted": hinted,
        "rest": rest,
        "fields": fields,
    }


def summarize(trials):
    """Pool the costs by sounding note, resampling whole songs."""
    records = list(trials.values())
    n = len(records)
    w = np.random.default_rng(413390).multinomial(n, np.full(n, 1 / n), size=5000)
    notes = np.asarray([r["notes"] for r in records], dtype=np.float64)
    denominator = np.einsum("ij,j->i", w, notes)
    summary = {"songs": n, "notes": int(notes.sum())}
    for measure in ("total", "hinted", "rest"):
        values = {arm: np.array([r[measure][arm] for r in records]) for arm in ARMS}
        result = {
            arm: float(total.sum() / notes.sum()) for arm, total in values.items()
        }
        for control in ("binding", "removed"):
            delta = values["echo"] - values[control]
            samples = np.einsum("ij,j->i", w, delta) / denominator
            lo, hi = np.quantile(samples, [0.025, 0.975])
            result["vs_" + control] = {
                "mean_change": float(delta.sum() / notes.sum()),
                "low": lo,
                "high": hi,
            }
        summary[measure] = result
    summary["fields"] = {}
    for k, row in records[0]["fields"].items():
        sums = {key: sum(r["fields"][k][key] for r in records) for key in row}
        count = sums.pop("n")
        summary["fields"][k] = {
            "n": count,
            **{key: value / count if count else None for key, value in sums.items()},
        }
    return summary


def complete(x):
    if x[-1, sc.KIND] == sc.EOS and x[:, sc.COUNT].sum() > 0:
        yield True


def main():
    root = Path("data/research")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=root / "binding/best.pt")
    parser.add_argument("--weights", type=Path, default=root / "echo/best.pt")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--out", type=Path, default=root / "echo/echo-cost.json")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    def fingerprint():
        return {
            key: sha(getattr(args, key))
            for key in ("control", "weights", "cache", "overlap")
        }

    inputs = fingerprint()
    control, other, a, s = checkpoint(args.control)
    model, codec, b, step = checkpoint(args.weights)
    if (
        args.count <= 0
        or s != step
        or a["digest"] != b["digest"]
        or other.vocab != codec.vocab
        or model.context != control.context
        or not control.binding
        or not model.binding
        or control.echo
        or not model.echo
        or not a["references"]
        or not b["references"]
    ):
        parser.error("Use a matched pair of Binding and Echo checkpoints")
    trials = {}
    for sid, raw, _ in examples(
        args.cache, codec, args.overlap, model.context, args.count, find=complete
    ):
        verify(raw, codec)
        trials[sid] = measure(control, model, raw)
        if len(trials) % 16 == 0:
            print(len(trials), sid, flush=True)
    if inputs != fingerprint():
        raise ValueError("Input changed during scoring")
    summary = summarize(trials)
    write(
        args.out,
        {
            "version": 1,
            "step": step,
            "inputs": inputs,
            "songs": trials,
            "summary": summary,
        },
    )
    print(summary["total"], flush=True)


if __name__ == "__main__":
    main()
