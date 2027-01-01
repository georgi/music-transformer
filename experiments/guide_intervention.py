"""Does a one-bar change to the outline redirect the first pitched part?

At a planned distant return there must be two legal, distinct earlier
parts of the same instrument. Neither selection nor the alternative looks
at the choice actually made. Only the desired lag is varied. The harmony,
instrument count, activity, musical prefix, program and meter stay fixed.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import write
from experiments.metrics import bootstrap_delta
from experiments.part_intervention import examples
from src import outline as ol
from src import score_codec as sc


def candidates(rows):
    history = {}
    seen = set()
    guide = np.flatnonzero(rows[:, sc.KIND] == ol.OUTLINE)
    meters = rows[rows[:, sc.KIND] == sc.BAR, sc.A]
    for q in np.flatnonzero(rows[:, sc.KIND] == sc.TRACK).tolist():
        pg, bar = int(rows[q, sc.A]), int(rows[q, sc.MEASURE])
        if pg == sc.DRUM:
            continue
        meter = int(meters[bar - 1])
        parts = history.setdefault((pg, meter), {})
        if bar not in seen:
            seen.add(bar)
            j = int(guide[bar - 1])
            lag = int(rows[j, sc.A]) - sc.NEW
            if lag >= 8 and bar - lag in parts:
                # The reference grammar permits only the latest occurrence
                # of a distinct root. Resolve aliases before testing it.
                legal = {}
                for d in range(1, min(bar, sc.MAX_LAG + 1)):
                    root = parts.get(bar - d)
                    if root and rows[guide[bar - d - 1], sc.B] != ol.NO_TONE:
                        legal.setdefault(root, d)
                root = parts[bar - lag]
                others = [d for r, d in legal.items() if r != root and d >= 8]
                if others:
                    alternate = min(others, key=lambda d: abs(d - lag))
                    yield {
                        "query": q,
                        "guide": j,
                        "bar": bar,
                        "program": pg,
                        "plan_lag": lag,
                        "lag": legal[root],
                        "other": alternate,
                        "legal": [0, *legal.values()],
                    }
        parts[bar] = q if rows[q, sc.B] == sc.NEW else int(rows[q, sc.LINK])


@torch.inference_mode()
def measure(model, raw, trial):
    if not model.outline or model.training:
        raise ValueError("An evaluated outline model is required")
    q, j = trial["query"], trial["guide"]
    y = torch.tensor(raw[q], dtype=torch.long, device=model.a_start.device)
    x = torch.tensor(raw[:q], dtype=torch.long, device=y.device).repeat(3, 1, 1)
    x[1, j, sc.A] = sc.NEW + trial["other"]
    x[2, j, sc.A] = sc.NEW
    names = ("original", "redirect", "new", "projection", "token")
    # OutlineMemory changes the details of the current measure. Only the
    # outline row itself differs elsewhere. Exchange it to isolate the two
    # paths, keeping the other path on the original trajectory.
    inputs = model.outline(model.embed(x), x)
    projected, token = inputs[1].clone(), inputs[0].clone()
    projected[j] = inputs[0, j]
    token[j] = inputs[1, j]
    conditions = torch.cat([inputs, projected[None], token[None]])
    rows = x[[0, 1, 2, 0, 1]]
    if model.binding:
        # Keep all transformer inputs on the clean trajectory and change
        # only the direct destination of the extra output action.
        names += ("binding",)
        conditions = torch.cat([conditions, inputs[:1]])
        rows = torch.cat([rows, x[:1]])
    out = []
    prefixes = []
    for start in range(0, len(conditions), 2):
        z, r = conditions[start : start + 2], rows[start : start + 2]
        if model.parts:
            z = model.parts(z, r)
        if model.form:
            z = model.form(z, r[..., sc.KIND])
        h = model.decode_embeddings(z, r).last_hidden_state
        out.append(h[:, -1].clone())
        if model.pointer:
            prefixes.append(h)
    state = model.project(torch.cat(out))
    for i, t in enumerate(model._ids(y)[:2]):
        state, logits = model.attribute_step(state, i, t.expand(len(names)))
    if model.pointer or model.binding or model.profile:
        targets = torch.cat(
            [rows[:, 1:], y[None, None].expand(len(rows), 1, -1)], dim=1
        )
    if model.pointer:
        logits = model.pointer(logits, state, torch.cat(prefixes), targets, last=True)
    if model.binding:
        # The projection and token conditions must both keep the original
        # destination. Only redirect, new and binding alter this path.
        targets[:, j - 1, sc.A] = x[[0, 1, 2, 0, 0, 1], j, sc.A]
        logits = model.binding(logits, state, targets, last=True)
    if model.profile:
        logits = model.profile(logits, targets, last=True)
    support = trial["legal"]
    probs = logits[:, support].float().softmax(-1)
    estimates = {}
    for name, row in zip(names, probs.tolist()):
        p, alt = [row[support.index(trial[k])] for k in ("lag", "other")]
        estimates[name] = {"target": p, "other": alt, "new": row[0], "margin": p - alt}
    return {
        **trial,
        "observed": int(y[sc.B]) - sc.NEW,
        "estimates": estimates,
    }


def summarize(trials):
    def values(name):
        return {k: r["estimates"][name] for k, r in trials.items()}

    base = values("original")
    stats = {
        "songs": len(trials),
        "observed": float(
            np.mean([r["observed"] == r["lag"] for r in trials.values()])
        ),
    }
    for mode in next(iter(trials.values()))["estimates"]:
        data = values(mode)
        stats[mode] = {
            k: float(np.mean([r[k] for r in data.values()]))
            for k in ("target", "other", "new", "margin")
        }
        if mode != "original":
            stats[mode]["delta"] = bootstrap_delta(base, data, "margin")
    return stats


def main():
    from experiments.score_panel import checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.outline or not run["references"]:
        parser.error("Choose an outline model with references")
    model.to(args.device)
    trials = {}
    for j, rows, trial in examples(
        args.cache, codec, args.overlap, model.context, args.count, find=candidates
    ):
        trials[j] = measure(model, rows, trial)
        if len(trials) % 16 == 0:
            print(len(trials), j, flush=True)
    stats = summarize(trials)
    write(
        args.out,
        {
            "weights": digest,
            "step": step,
            "device": args.device,
            "summary": stats,
            "songs": trials,
        },
    )
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
