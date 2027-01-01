"""Measure the learned pitch-class correction on held-out music.

Use the first pitched note of a freshly written instrument in a bar, so no
melodic pitch is forbidden by within-chord ordering. Require some instrument
already sounding, without filtering on the target pitch. The residual is
measured with a single pitch class in the attack or sustain input while the
transformer state stays fixed. Also sweep the gain on the *natural* inputs.
All estimates weight songs equally, then eligible queries within each song.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import write
from experiments.part_intervention import examples
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src import score_echo as se
from src import score_vertical as sv

GAINS = (0, 0.5, 1, 1.25, 1.5)
MEASURES = ("bits", "same", "neighbor", "tv")


def windows(rows):
    masks = sv.encode(rows)
    indices = (
        np.flatnonzero(
            (rows[:-1, sc.KIND] == sc.TRACK)
            & (rows[:-1, sc.B] == sc.NEW)
            & (rows[1:, sc.KIND] == sc.NOTE)
            & (rows[1:, sc.PROGRAM] != sc.DRUM)
            & masks[1:].any(-1)
        )
        + 1
    )
    if len(indices):
        yield indices, masks[indices]


def classes(masks):
    """Two possibly overlapping events for polyphonic contexts."""
    both = masks[:, 0] | masks[:, 1]
    near = sv.rotate(both, 1) | sv.rotate(both, -1)
    pitch = 1 << (torch.arange(sc.PITCHES, device=masks.device) % 12)
    return [(x[:, None] & pitch) != 0 for x in (both, near)]


def responses(head, state, base):
    """Centered log2 score per interval above the single input class."""
    result = {}
    for mode, fields in (("attack", (1, 0)), ("held", (0, 1))):
        one = state.new_tensor(fields, dtype=torch.long).expand(len(state), -1)
        delta = head(torch.zeros_like(base), state, one)[:, :12]
        result[mode] = (delta - delta.mean(-1, keepdim=True)) / math.log(2)
    return result


@torch.inference_mode()
def measure(model, rows, selected):
    if model.onsets:
        raise ValueError("Use the original vertical model without onset commitments")
    indices, masks = selected
    x = torch.as_tensor(rows, dtype=torch.long)
    masks = torch.as_tensor(masks, dtype=torch.long)
    target = x[indices]
    h = model.hidden(x[None, : int(indices[-1])])[0, indices - 1]
    state = model.project(h)
    for i, t in enumerate(model._ids(target)[:2]):
        state, base = model.attribute_step(state, i, t)
    if model.echo:
        idx, suggestions = se.suggestions(x[None, 1:])
        chosen = torch.searchsorted(idx, torch.as_tensor(indices - 1))
        lookup = (torch.arange(len(target)), suggestions[chosen])
        base = model.echo(base[None], state[None], lookup, sc.B)[0]
    delta = model.vertical(torch.zeros_like(base), state, masks)[:, : sc.PITCHES]
    single = responses(model.vertical, state, base)
    base = base[:, : sc.PITCHES].float()
    pitches = target[:, sc.B] - 1
    same, neighbor = classes(masks)
    index = torch.arange(len(target)), pitches
    gains = {}
    original = base.softmax(-1)
    for gain in GAINS:
        logp = (base + gain * delta).log_softmax(-1)
        p = logp.exp()
        gains[str(gain)] = {
            "bits": float(-logp[index].mean() / math.log(2)),
            "same": float((same * p).sum(-1).mean()),
            "neighbor": float((neighbor * p).sum(-1).mean()),
            "tv": float(0.5 * (original - p).abs().sum(-1).mean()),
        }
    return {
        "queries": len(target),
        "observed": {
            "same": float(same[index].float().mean()),
            "neighbor": float(neighbor[index].float().mean()),
        },
        "response": {key: val.mean(0).tolist() for key, val in single.items()},
        "gains": gains,
    }


def summarize(trials):
    entries = list(trials.values())
    bootstrap = np.random.default_rng(55099).integers(
        len(entries), size=(5000, len(entries))
    )

    def estimate(values):
        x = np.asarray(list(values))
        low, high = np.quantile(x[bootstrap].mean(1), [0.025, 0.975], axis=0)
        return {"mean": x.mean(0).tolist(), "low": low.tolist(), "high": high.tolist()}

    result = {
        "songs": len(entries),
        "queries": sum(x["queries"] for x in entries),
        "observed": {
            k: estimate(x["observed"][k] for x in entries) for k in ("same", "neighbor")
        },
        "response": {
            k: estimate(x["response"][k] for x in entries) for k in ("attack", "held")
        },
        "gains": {},
    }
    for g in map(str, GAINS):
        stats = {k: estimate(x["gains"][g][k] for x in entries) for k in MEASURES}
        stats["bits_change"] = estimate(
            x["gains"][g]["bits"] - x["gains"]["1"]["bits"] for x in entries
        )
        result["gains"][g] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.vertical or args.count < 1:
        parser.error("Use a vertical model with a positive song count")
    if sha(args.weights) != digest:
        raise RuntimeError("Checkpoint changed during load")
    trials = {}
    for j, rows, selected in examples(
        args.cache,
        codec,
        args.overlap,
        model.context,
        args.count,
        find=windows,
        references=run["references"],
    ):
        trials[j] = measure(model, rows, selected)
        if len(trials) % 16 == 0:
            print(len(trials), j, flush=True)
    stats = summarize(trials)
    write(
        args.out, {"weights": digest, "step": step, "summary": stats, "songs": trials}
    )
    print(step, stats["songs"], stats["queries"])
    for k, s in stats["response"].items():
        print(k, np.round(s["mean"], 2).tolist())
    for k, s in stats["gains"].items():
        print(k, *(round(s[f]["mean"], 4) for f in MEASURES), s["bits_change"])


if __name__ == "__main__":
    main()
