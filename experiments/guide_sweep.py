"""Measure the immediate and history-dependent effects of a plan-following bonus.

Each frozen panel supplies full generated histories. Give the same next pitched
track a different bonus while holding history and program fixed. The difference
with full resampling also reflects changes to instrumentation and eligibility.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint, verify_sample
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from src import outline as ol
from src import score_codec as sc
from src.score_sampling import Policy

BONUSES = (0, 0.5, 1, 1.25, 1.5, 2, 3, 4)


def shift(p, amount, temperature):
    """The named part has exactly one canonical lag per eligible track."""
    factor = np.exp(amount / temperature)
    return p * factor / (1 + p * (factor - 1))


@torch.inference_mode()
def measure(model, codec, rows, trace, policy):
    x = torch.as_tensor(rows, dtype=torch.long)
    history = []
    _, legal = alternatives(x, codec, True, history_features=history, min_lag=8)
    tracks = (x[:, sc.KIND] == sc.TRACK).nonzero().flatten()
    if not len(tracks):
        return None
    n = int((x[:, sc.KIND] == sc.BAR).sum()) - int(
        int(x[-1, sc.KIND]) not in (sc.EOS, sc.MORE)
    )
    features = torch.as_tensor(np.asarray(history)).long()
    target = features[:, :, 1].bool()
    assert (target.sum(-1) <= 1).all()
    active = (x[tracks, sc.A] != sc.DRUM) & target.any(1) & (x[tracks, sc.MEASURE] <= n)
    if not active.any():
        return None
    h = model.hidden(x[None, :-1])[0]
    base = reference_probs(
        model, h, x[1:], legal, Policy(temperature=policy.temperature)
    )
    guide = (base * target).sum(-1)
    lag = x[tracks, sc.B] - sc.NEW
    accepted = target.gather(1, lag[:, None])[:, 0]
    if trace is not None:
        actual = reference_probs(model, h, x[1:], legal, policy, features)
        taken = actual.gather(1, lag[:, None])[:, 0]
        events = np.flatnonzero(trace[:, 1] == sc.B)
        idx = trace[events, 0].astype(int)
        sel = events[rows[idx, sc.KIND] == sc.TRACK]
        np.testing.assert_array_equal(trace[sel, 0], tracks.numpy())
        np.testing.assert_array_equal(trace[sel, 2], (lag + sc.NEW).numpy())
        max_error = float(np.max(np.abs(trace[sel, 4] - taken.numpy())))
        if max_error > 2e-4:
            raise ValueError(f"Trace disagrees with replay by {max_error}")
        np.testing.assert_allclose(
            (actual * target).sum(-1)[active].numpy(),
            shift(
                guide[active].double().numpy(),
                policy.alignment_bias,
                policy.temperature,
            ),
            atol=2e-6,
        )
    else:
        max_error = None
    return {
        "probabilities": guide[active].tolist(),
        "positions": tracks[active].tolist(),
        "followed": int(accepted[active].sum()),
        "error": max_error,
    }


def summarize(songs, policy):
    values = [x for x in songs.values() if x]
    p = np.concatenate([s["probabilities"] for s in values])
    return {
        "eligible_songs": len(values),
        "eligible_tracks": len(p),
        "actual": sum(s["followed"] for s in values) / len(p),
        "max_error": max(s["error"] for s in values),
        "fixed_history": {
            str(b): float(shift(p, b, policy.temperature).mean()) for b in BONUSES
        },
    }


def matched(left, right, base, treatment):
    """Keep the plan, song, bar and eligible instrument fixed across histories."""
    if base["panel"]["seeds"] != treatment["panel"]["seeds"]:
        raise ValueError("Mismatched panels")

    def at(folder, info, seed):
        prefix = folder / f"sample-{seed}"
        verify_sample(prefix, seed)
        with np.load(prefix.with_suffix(".score.npz"), allow_pickle=False) as d:
            rows = d["score"]
        chart = rows[rows[:, sc.KIND] == ol.OUTLINE]
        song = info["songs"][str(seed)]
        if not song:
            return chart, {}
        table = {}
        for i, p in zip(song["positions"], song["probabilities"], strict=True):
            bar, program = rows[i, [sc.MEASURE, sc.PROGRAM]]
            if rows[i, sc.KIND] != sc.TRACK or program == sc.DRUM:
                raise ValueError("Unexpected track query")
            table[(int(bar), int(program))] = p
        return chart, table

    n = 0
    means = [{}, {}]
    for seed in base["panel"]["seeds"]:
        plan, x = at(left, base, seed)
        alt, y = at(right, treatment, seed)
        if not np.array_equal(plan, alt):
            raise ValueError("Different plan across histories")
        shared = sorted(x.keys() & y.keys())
        n += len(shared)
        if shared:
            for dest, vals in zip(means, (x, y), strict=True):
                p = np.array([vals[k] for k in shared])
                dest[seed] = {str(b): float(shift(p, b, 0.95).mean()) for b in BONUSES}
    if not n:
        raise ValueError("No matching instruments and bars")
    return {
        "shared": n,
        "songs": len(means[0]),
        "mean": [
            {str(b): float(np.mean([s[str(b)] for s in d.values()])) for b in BONUSES}
            for d in means
        ],
        "change": {
            str(b): bootstrap_delta(means[0], means[1], str(b)) for b in BONUSES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.outline or not run["references"] or sha(args.weights) != digest:
        parser.error("Use a stable outline checkpoint with references")
    results = {}
    plans = {}
    for folder in args.folders:
        panel = read(folder / "panel.json")
        policy = Policy(**panel["policy"])
        expected = Policy(
            temperature=0.95,
            alignment_bias=policy.alignment_bias,
            alignment_min_lag=8 if policy.alignment_bias else 1,
        )
        if (
            panel["weights_sha256"] != digest
            or panel["step"] != step
            or policy != expected
            or folder.name in results
        ):
            parser.error("Use matched panels with only the distant plan bonus varying")
        if plans and panel["seeds"] != list(plans):
            raise ValueError("Mismatched seeds")
        records = {}
        for seed in panel["seeds"]:
            prefix = folder / f"sample-{seed}"
            verify_sample(prefix, seed)
            with np.load(prefix.with_suffix(".score.npz"), allow_pickle=False) as d:
                rows = d["score"]
                chart = rows[rows[:, sc.KIND] == ol.OUTLINE]
                if not np.array_equal(plans.setdefault(seed, chart), chart):
                    raise ValueError("Different plan on a paired example")
                records[seed] = measure(model, codec, rows, d["trace"], policy)
            if len(records) % 8 == 0:
                print(folder.name, len(records), flush=True)
        s = summarize(records, policy)
        counts = read(folder / "phrases.json")["summary"]["distant"]["counts"]
        if counts["present"] != s["eligible_tracks"] or counts["matched"] != round(
            s["actual"] * s["eligible_tracks"]
        ):
            raise ValueError("Distant phrase analysis disagrees with replay")
        results[folder.name] = {
            "panel": panel,
            "songs": {str(k): v for k, v in records.items()},
            "summary": s,
        }
        print(s, flush=True)
    control = args.folders[0]
    pairs = {
        other.name: matched(control, other, results[control.name], results[other.name])
        for other in args.folders[1:]
    }
    write(
        args.out, {"weights": digest, "step": step, "panels": results, "paired": pairs}
    )


if __name__ == "__main__":
    main()
