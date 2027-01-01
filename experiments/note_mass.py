"""What happens if illegal pitch mass flows back to the event decision?

Condition the next pitched note on legal position and pitch together. Compare
with the sampler's original separate normalizations on identical histories.
Do not score generated notes as evidence of generalization to real pieces.
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.paired_loss import paired_bits
from experiments.score_panel import checkpoint, verify_sample
from src import score_codec as sc

VERSION = 1
GROUPS = ("all", "last", "wide", "wide_last", "wide_earlier", "extreme")


def allowed(x, i, limits):
    rows = x[i]
    width = torch.tensor(limits)[x[x[:, 0] == sc.BAR, sc.A][rows[:, sc.MEASURE] - 1]]
    last = rows[:, sc.A] == width
    stop = rows[:, sc.MEASURE] == x[1, sc.A]
    final = x[x[:, 0] == sc.DECLARE, sc.A][-1]
    choices = torch.zeros((len(i), sc.MORE + 1), dtype=torch.bool)
    choices[:, sc.BAR] = ~stop
    choices[:, sc.TRACK] = rows[:, sc.PROGRAM] < final
    choices[:, sc.NOTE] = (~last) | (rows[:, sc.B] < sc.PITCHES)
    choices[:, sc.EOS] = choices[:, sc.MORE] = stop
    pos = torch.arange(1, sc.POSITIONS + 1)[None]
    onset = rows[:, sc.A, None]
    valid = (pos >= onset + (rows[:, sc.B, None] == sc.PITCHES)) & (
        pos <= width[:, None]
    )
    previous = x[i - 1]
    same = (previous[:, 0] == sc.NOTE) & (previous[:, sc.A] == rows[:, sc.A])
    j = torch.arange(len(i))
    counts = j + 1 - torch.where(same, 0, j).cummax(0).values
    return choices, valid, last, counts


def condition(event, positions, pitches, legal, valid, onset, pitch, follows, temp):
    """Return exact NLL changes under the proposed joint conditional.

    Given a valid next note, local normalization divides by legal position
    mass and (for another simultaneous note) legal pitch mass. The joint
    conditional has one normalizer for all outcomes including ending a part.
    Everything after the pitch cancels in the log likelihood ratio.
    """
    idx = torch.arange(len(event))
    lk = (event.double() / temp).masked_fill(~legal, -torch.inf).log_softmax(-1)
    la = (positions.double() / temp).log_softmax(-1)
    lb = (pitches.double() / temp).log_softmax(-1)
    pos = torch.arange(1, sc.POSITIONS + 1)[None]
    good_pitch = torch.arange(1, sc.PITCHES + 1)[None] > pitch[:, None]
    log_b = lb.masked_fill(~good_pitch, -torch.inf).logsumexp(-1)
    local_a = la.masked_fill(~valid, -torch.inf)
    log_a = local_a.logsumexp(-1)
    combined = local_a + torch.where(pos == onset[:, None], log_b[:, None], 0.0)
    log_valid = combined.logsumexp(-1)
    event_weights = lk.clone()
    event_weights[:, sc.NOTE] += log_valid
    log_z = event_weights.logsumexp(-1)
    next_note = follows[:, sc.KIND] == sc.NOTE
    same = next_note & (follows[:, sc.A] == onset)
    diff = log_z - torch.where(next_note, log_a, 0.0) - torch.where(same, log_b, 0.0)
    normalizer = torch.where(torch.isfinite(log_a), log_a, 0.0)
    local = lk[:, sc.NOTE] + local_a[idx, onset - 1] - normalizer
    joint = lk[:, sc.NOTE] + combined[idx, onset - 1] - log_z
    info = {
        "local": local.exp(),
        "joint": joint.exp(),
        "observed": same.double(),
        "delta_bits": diff / math.log(2),
        "valid_note": log_valid.exp(),
        "valid_pitch": log_b.exp(),
    }
    if not all(torch.isfinite(v).all() for v in info.values()):
        raise ValueError("Nonfinite probabilities or illegal observed choice")
    return info


@torch.inference_mode()
def trial(model, codec, raw, temp=0.95):
    x = torch.as_tensor(raw, dtype=torch.long)
    i = torch.where((x[:-1, 0] == sc.NOTE) & (x[:-1, sc.PROGRAM] != sc.DRUM))[0]
    if not len(i):
        return {}
    legal, valid, last, counts = allowed(x, i, codec.limits)
    onset = x[i, sc.A]
    h = model.hidden(x[None, :-1])[0, i]
    k = torch.full((len(i),), sc.NOTE, dtype=torch.long)
    state, a = model.attribute_step(model.project(h), 0, k)
    _, b = model.attribute_step(state, 1, model._index(onset, model.a_start[k]))
    v = condition(
        model.event_head(h),
        a[:, : sc.POSITIONS],
        b[:, : sc.PITCHES],
        legal,
        valid,
        onset,
        x[i, sc.B],
        x[i + 1],
        temp,
    )
    wide = counts >= 7
    masks = (torch.ones_like(last), last, wide, wide & last, wide & ~last, counts >= 12)
    return {
        label: {
            "n": int(mask.sum()),
            **{key: float(item[mask].sum()) for key, item in v.items()},
        }
        for label, mask in zip(GROUPS, masks, strict=True)
    }


def summarize(trials):
    report = {}
    for g in GROUPS:
        values = [t[g] for t in trials.values() if t]
        n = np.asarray([r["n"] for r in values])
        present = n > 0
        if not present.any():
            continue
        delta = np.asarray([r["delta_bits"] for r in values])
        report[g] = {
            "songs": int(present.sum()),
            "n": int(n.sum()),
            **{
                k: sum(r[k] for r in values) / int(n.sum())
                for k in ("local", "joint", "observed", "valid_note", "valid_pitch")
            },
            **paired_bits(np.zeros(present.sum()), delta[present], n[present]),
        }
    return report


def songs(root, cache, overlap, codec, count, folder=None):
    eligible = [
        int(i) for i, r in read(overlap)["8"]["records"].items() if not r["matches"]
    ]
    selected = random.Random(28617).sample(sorted(eligible), count)
    with np.load(cache, allow_pickle=False) as data:
        val = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    for i in selected:
        yield "recorded", str(i), list(codec.windows(val[i]))
    if folder is None:
        folder = root / "development"
    if read(folder / "panel.json")["weights_sha256"] != sha(root / "best.pt"):
        raise ValueError("Different generation checkpoint")
    for seed in range(71001, 71033):
        p = folder / f"sample-{seed}"
        verify_sample(p, seed)
        with np.load(p.with_suffix(".score.npz"), allow_pickle=False) as z:
            yield "generated", str(seed), [z["score"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path("data/research")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--generated",
        type=Path,
        help="Verified development panel for this checkpoint (defaults to ROOT/development)",
    )
    parser.add_argument("--cache", type=Path, default=default / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=default / "validation-overlap.json"
    )
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = args.root / "best.pt"
    model, codec, _, step = checkpoint(weights)
    if any([model.onsets, model.echo, model.vertical, model.outline]):
        parser.error("Use a plain Score note head")
    trials = {"recorded": {}, "generated": {}}
    for split, key, pieces in songs(
        args.root, args.cache, args.overlap, codec, args.count, args.generated
    ):
        t = [trial(model, codec, p) for p in pieces]
        nonempty = [r for r in t if r]
        trials[split][key] = (
            {
                g: {k: sum(r[g][k] for r in nonempty) for k in nonempty[0][g]}
                for g in GROUPS
            }
            if nonempty
            else {}
        )
        if len(trials[split]) % 16 == 0:
            print(split, len(trials[split]), flush=True)
    summary = {k: summarize(t) for k, t in trials.items()}
    write(
        args.root / "note-mass.json",
        {
            "version": VERSION,
            "weights": sha(weights),
            "step": step,
            "summary": summary,
            "songs": trials,
        },
    )
    print(summary["recorded"]["all"], flush=True)


if __name__ == "__main__":
    main()
