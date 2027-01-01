"""Generate the rest of the guitar bar after one chord or one cache edit."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.chord_memory import vamp
from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta, table
from experiments.score_panel import checkpoint, verify_sample
from experiments.stack_source import continue_part
from src import score_codec as sc
from src.score_sampling import Policy

SEEDS = range(864001, 864065)
ARMS = ("major", "minor", "softer", "value", "key")


def describe(notes, codec):
    """Keep sounding MIDI pitches and the sixteenth-note grid for listening."""
    groups = {}
    music = []
    pitch = table(codec.vocab, "Pitch")
    velocity = table(codec.vocab, "Velocity")
    for row in notes:
        tick = int(row[sc.A]) - 1
        p = int(pitch[codec.pitches[row[sc.B]]])
        v = int(velocity[codec.velocities[row[sc.VELOCITY]]])
        music.append([tick, p, v, int(row[sc.DURATION])])
        if tick > 0:
            groups.setdefault(tick, []).append(p)
    stats = {
        "attacks": len(groups),
        "B": sum(59 in g for g in groups.values()),
        "Bb": sum(58 in g for g in groups.values()),
        "width": sum(map(len, groups.values())) / len(groups) if groups else None,
        "notes": sum(map(len, groups.values())),
    }
    return stats, music


@torch.inference_mode()
def trial(model, codec, raw, head, seeds=SEEDS, batch=8):
    idx, scores = vamp(raw, codec)
    first = int(idx[0])
    start = int(raw[first, sc.LINK]) + 1
    end = int(np.flatnonzero(raw[first:, sc.A] != 1)[0]) + first
    if not start <= first < end or raw[first, sc.A] != 1:
        raise ValueError("Expected the first chord of bar 61")
    major, minor, soft = scores[:, :end]
    layer, j = (int(s) - 1 for s in head.split("."))
    baseline = torch.tensor(major, dtype=torch.long)[None]
    history = model.decode_embeddings(
        model.contextualize(baseline), baseline, cache=True
    )
    reference = history.past_key_values.layers[layer]
    donor = {
        name: getattr(reference, name)[0, j, first].clone()
        for name in ("keys", "values")
    }
    result = {}
    for arm in ARMS:
        prefix = {"major": major, "softer": soft}.get(arm, minor)

        def patch(cache, arm=arm):
            name = arm + "s"
            getattr(cache.layers[layer], name)[0, j, first] = donor[name]

        parts = continue_part(
            model,
            codec,
            prefix,
            Policy(),
            seeds,
            batch,
            full=True,
            edit=patch if arm in ("key", "value") else None,
        )
        stats, events = {}, {}
        for s, part in zip(seeds, parts, strict=True):
            stats[str(s)], events[str(s)] = describe(list(prefix[start:]) + part, codec)
        summary = {}
        for k in next(iter(stats.values())):
            xs = [v[k] for v in stats.values() if v[k] is not None]
            summary[k] = float(np.mean(xs)) if xs else None
        result[arm] = {"summary": summary, "stats": stats, "events": events}
        print(arm, summary, flush=True)
    for arm, data in result.items():
        if arm == "major":
            continue
        base = "minor" if arm in ("value", "key") else "major"
        data["against"] = base
        data["paired"] = {
            metric: bootstrap_delta(result[base]["stats"], data["stats"], metric)
            for metric in data["summary"]
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/research/augmented"))
    args = p.parse_args()
    root = args.root
    torch.set_num_threads(1)
    weights = root / "best.pt"
    prior = root / "chord-memory.json"
    selected = read(prior)
    path = root / "listening" / "sample-7"
    verify_sample(path, 7)
    source = path.with_suffix(".score.npz")
    if sha(weights) != selected["weights"] or sha(source) != selected["sample"]:
        raise ValueError("Head belongs to another model or sample")
    model, codec, _, step = checkpoint(weights)
    with np.load(source, allow_pickle=False) as d:
        raw = d["score"]
    result = trial(model, codec, raw, selected["head"])
    write(
        root / "chord-reply.json",
        {
            "version": 1,
            "step": step,
            "weights": sha(weights),
            "prior": sha(prior),
            "head": selected["head"],
            "seeds": list(SEEDS),
            "arms": result,
        },
    )


if __name__ == "__main__":
    main()
