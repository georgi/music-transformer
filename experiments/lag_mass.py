"""Measure how much intended reuse is lost to the score grammar and temperature.

Replay saved continuation histories. Only recorded outcomes provide a proper
scoring rule for agreement with musicians. Alternatives on generated histories
are one-decision counterfactuals, with all past decisions held fixed.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from src import score_codec as sc
from src.score_sampling import Policy

MODES = ("recorded", "notes", "choices", "free")
BASE = "sample"


def redirects(rows):
    """Lag -> most recent legal name for that exact part, or -1 if absent."""
    history = {}
    maps = []
    meter = None
    for i, row in enumerate(rows):
        if row[sc.KIND] == sc.BAR:
            meter = int(row[sc.A])
        if row[sc.KIND] != sc.TRACK:
            continue
        bar, program = int(row[sc.MEASURE]), int(row[sc.A])
        past = history.setdefault((program, meter), {})
        names = {0: 0}
        destinations = np.full(sc.MAX_LAG + 1, -1, dtype=int)
        destinations[0] = 0
        for distance in range(1, min(bar, sc.MAX_LAG + 1)):
            root = past.get(bar - distance)
            if root is not None:
                destinations[distance] = names.setdefault(root, distance)
        maps.append(destinations)
        past[bar] = int(row[sc.LINK]) or i
    return torch.as_tensor(np.asarray(maps).reshape(-1, sc.MAX_LAG + 1))


def alternatives_for_mass(raw, legal, redirect, temperature):
    """Condition the raw distribution in three ways without using outcome labels."""
    if raw.shape != legal.shape or raw.shape != redirect.shape or not legal[:, 0].all():
        raise ValueError("Incompatible reference supports")
    if not torch.equal(redirect == torch.arange(raw.size(1)), legal):
        raise ValueError("Latest occurrence and sampler disagree")
    if not legal.gather(1, redirect.clamp_min(0)).all():
        raise ValueError("Redirection must land on an available part")

    def normalize(x):
        return x / x.sum(1, keepdim=True)

    def partition(p):
        # Keep the mass of each distance class with any available candidates.
        # Within a class keep the relative odds of the legal candidates.
        out = torch.zeros_like(p)
        for group in (slice(0, 1), slice(1, 8), slice(8, None)):
            q = p[:, group]
            possible = q * legal[:, group]
            den = possible.sum(1, keepdim=True)
            out[:, group] = possible * (q.sum(1, keepdim=True) / den.clamp_min(1e-100))
        return normalize(out)

    raw = raw.double()
    tempered = normalize(raw ** (1 / temperature))
    alias = torch.zeros_like(tempered).scatter_add_(
        1, redirect.clamp_min(0), tempered * (redirect >= 0)
    )
    return {
        BASE: normalize(tempered * legal),
        "unit": normalize(raw * legal),
        "alias": normalize(alias),
        "groups": partition(tempered),
        "groups_unit": partition(raw),
    }


def measurements(p, labels):
    use = 1 - p[:, 0]
    far = p[:, 8:].sum(1)
    bits = -p.gather(1, labels[:, None]).log2()
    return {
        "reuse": float(use.mean()),
        "distant": float(far.mean()),
        "reuse_brier": float(((use - (labels > 0).double()) ** 2).mean()),
        "distant_brier": float(((far - (labels >= 8).double()) ** 2).mean()),
        "bits": float(bits.mean()),
    }


@torch.inference_mode()
def measure(model, codec, rows, start, horizon, temperature):
    x = torch.as_tensor(rows, dtype=torch.long)
    _, legal = alternatives(x, codec, True)
    tracks = x[x[:, sc.KIND] == sc.TRACK]
    which = (
        (tracks[:, sc.A] != sc.DRUM)
        & (tracks[:, sc.MEASURE] >= start)
        & (tracks[:, sc.MEASURE] < start + horizon)
    )
    if not which.any():
        return None
    hidden = model.hidden(x[None, :-1])[0]
    raw = reference_probs(
        model, hidden, x[1:], torch.ones_like(legal), Policy(temperature=1)
    )[which]
    legal = legal[which]
    names = redirects(rows)[which]
    labels = tracks[which, sc.B] - sc.NEW
    results = alternatives_for_mass(raw, legal, names, temperature)
    return {
        "n": len(labels),
        "observed": float((labels > 0).double().mean()),
        "observed_distant": float((labels >= 8).double().mean()),
        "illegal": float((raw * ~legal).sum(1).mean()),
        "alias_mass": float((raw * (~legal & (names >= 0))).sum(1).mean()),
        "missing_mass": float((raw * (names < 0)).sum(1).mean()),
        "alternatives": {k: measurements(p, labels) for k, p in results.items()},
    }


def summarize(trials, mode):
    songs = {s: data[mode] for s, data in trials.items() if data[mode] is not None}
    if not songs:
        return None
    sample = next(iter(songs.values()))
    out = {
        key: float(np.mean([d[key] for d in songs.values()]))
        for key in sample
        if key not in ("n", "alternatives")
    }
    out.update(songs=len(songs), choices=sum(r["n"] for r in songs.values()))
    stats = {}
    base = {k: r["alternatives"][BASE] for k, r in songs.items()}
    for key, metrics in sample["alternatives"].items():
        cand = {k: r["alternatives"][key] for k, r in songs.items()}
        stats[key] = {
            field: {
                "mean": float(np.mean([r[field] for r in cand.values()])),
                "change": bootstrap_delta(base, cand, field),
            }
            for field in metrics
        }
    return dict(out, alternatives=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = read(args.rollout / "result.json")
    spec = result["manifest"]
    model, codec, run, step = checkpoint(args.weights)
    if (
        sha(args.weights) != spec["weights"]
        or not run["references"]
        or step != spec["step"]
        or len(result["songs"]) != spec["count"]
        or spec != read(args.rollout / "panel.json")
    ):
        parser.error("Use a complete, matching continuation panel")
    policy = Policy(**spec["policy"])
    if policy != Policy(temperature=policy.temperature):
        parser.error("Expected a control rollout")
    cache = args.out.parent / (args.out.stem + "-songs")
    manifest_hash = sha(args.rollout / "panel.json")
    trials = {}
    for key, old in result["songs"].items():
        path = args.rollout / f"{int(key)}.npz"
        if sha(path) != old["sha"]:
            raise ValueError("Continuation archive changed")
        saved = cache / f"{int(key)}.json"
        identity = {
            "weights": spec["weights"],
            "manifest": manifest_hash,
            "sample": old["sha"],
            "tool": sha(Path(__file__)),
        }
        if saved.exists():
            trial = read(saved)
            if any(trial[k] != v for k, v in identity.items()):
                raise ValueError("Change output path for a different study")
        else:
            trial = dict(identity)
            with np.load(path, allow_pickle=False) as d:
                for mode in MODES:
                    trial[mode] = (
                        measure(
                            model,
                            codec,
                            d[mode],
                            spec["start"],
                            spec["horizon"],
                            policy.temperature,
                        )
                        if old[mode]["complete"]
                        else None
                    )
                    if trial[mode] is not None:
                        for k, f in (("reuse", "mass"), ("distant", "far_mass")):
                            mean = trial[mode]["alternatives"][BASE][k]
                            if abs(mean - old[mode]["all"][f]) > 2e-6:
                                raise ValueError(
                                    f"Sampler disagrees with recorded rollout {key} {mode}"
                                )
            write(saved, trial)
        trials[key] = trial
        print(len(trials), key, flush=True)
    summary = {k: summarize(trials, k) for k in MODES}
    write(args.out, {"manifest": spec, "summary": summary, "songs": trials})


if __name__ == "__main__":
    main()
