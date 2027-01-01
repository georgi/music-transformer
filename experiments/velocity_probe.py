"""Does changing a player's volume change the pitches the model expects?

Pair each recorded prefix with the same notes at different velocity levels.
Keep the original repeat signs and every time, pitch and duration fixed.
There is no resampling. Score a written pitch before feeding its velocity.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint, verify
from src import score_codec as sc
from src.score_augment import select

VERSION = 1
SEED = 79481


def shift(raw, seed):
    """Choose from the initial declarations without looking at the performance."""
    rng = random.Random(seed)
    declared = raw[raw[:, sc.KIND] == sc.DECLARE, sc.A]
    chosen = select(declared[declared > sc.DRUM], rng)
    deltas = np.zeros(sc.PROGRAMS + 1, dtype=int)
    for p in chosen:
        deltas[p] = rng.choice((-1, 1))
    signed = deltas[raw[:, sc.PROGRAM]]
    affected = (raw[:, sc.KIND] == sc.NOTE) & (signed != 0)
    alt = raw.copy()
    alt[affected, sc.VELOCITY] = np.clip(
        raw[affected, sc.VELOCITY] + signed[affected], 1, sc.DYNAMICS
    )
    return alt, affected


def panel(cache, pilot, audit, count, limit):
    screen, overlap = read(pilot)["plan"], read(audit)
    with np.load(cache, allow_pickle=False) as data:
        corpus = str(data["source_sha256"])
        codec = sc.ScoreCodec(json.loads(str(data["vocab"])))
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    if (
        screen["source_corpus"] != corpus
        or overlap["corpus"] != corpus
        or overlap["split"] != "validation"
        or overlap["songs"] != len(songs)
        or overlap["version"] != 1
        or sorted({m["song"] for m in overlap["matches"]}) != overlap["potential_songs"]
        or not 1 <= limit <= 8192
        or count < 1
    ):
        raise ValueError("Need the original pilot and validation overlap audit")
    skip = set(screen["song_ids"]["validation"]) | set(overlap["potential_songs"])
    ids = sorted(set(range(len(songs))) - skip)
    random.Random(SEED).shuffle(ids)
    selected = {}
    for i in ids:
        raw = next(iter(codec.windows(songs[i], 8192)))[:limit]
        alt, chosen = shift(raw, SEED + 1 + i)
        if not (raw[:, sc.VELOCITY] != alt[:, sc.VELOCITY]).any():
            continue
        verify(raw, codec)
        verify(alt, codec)
        selected[str(i)] = (raw, alt, chosen)
        if len(selected) == count:
            return selected, codec
    raise ValueError("Too few validation openings with a change in velocity")


@torch.inference_mode()
def trial(model, raw, alt, chosen):
    """Average over written pitched notes within one opening."""
    x = torch.tensor(np.stack((raw, alt)), dtype=torch.long)
    if not torch.equal(x[0, :, :3], x[1, :, :3]) or not torch.equal(
        x[0, :, 4:], x[1, :, 4:]
    ):
        raise ValueError("Only velocities may change")
    y = x[:, 1:]
    notes = (y[0, :, sc.KIND] == sc.NOTE) & (y[0, :, sc.PROGRAM] > sc.DRUM)
    changed = y[0, :, sc.VELOCITY] != y[1, :, sc.VELOCITY]
    affected = torch.as_tensor(chosen[1:]) & notes
    if not notes.any() or (changed & ~affected).any():
        raise ValueError("Need written pitched notes and a consistent edit")
    h = model.hidden(x[:, :-1])
    # A pitch is conditioned on the tick but not the current velocity.
    pitch = next(s for i, s in enumerate(model.logits(h, y)) if i == sc.B)
    lp = pitch[:, notes].double().log_softmax(-1)
    truth = y[:, notes, sc.B] - 1
    cost = -lp.gather(2, truth.unsqueeze(-1)).squeeze(-1) / math.log(2)
    tv = (lp[0].exp() - lp[1].exp()).abs().sum(-1) * 0.5
    row = {
        "digest": hashlib.sha256(x.numpy().astype("<i2").tobytes()).hexdigest(),
        "notes": int(notes.sum()),
        "selected": int(affected.sum()),
        "changed": int(changed.sum()),
        "bits": float(cost[0].mean()),
        "shifted_bits": float(cost[1].mean()),
        "penalty": float((cost[1] - cost[0]).mean()),
        "tv": float(tv.mean()),
    }
    for key, mask in (("selected_tv", affected), ("other_tv", ~affected)):
        take = mask[notes]
        row[key] = float(tv[take].mean()) if take.any() else None
    return row


def summary(rows, baseline=None):
    if baseline is not None and (
        rows.keys() != baseline.keys()
        or any(v["digest"] != baseline[k]["digest"] for k, v in rows.items())
    ):
        raise ValueError("Use the same scores and velocity shifts for both models")
    result = {
        key: sum(r[key] for r in rows.values())
        for key in ("notes", "selected", "changed")
    }
    for key in ("bits", "shifted_bits", "penalty", "tv", "selected_tv", "other_tv"):
        vals = [r[key] for r in rows.values() if r[key] is not None]
        result[key] = float(np.mean(vals)) if vals else None
        if baseline is not None:
            result["change_" + key] = bootstrap_delta(baseline, rows, key)
    return result


def main():
    root = Path("data/research")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=root)
    p.add_argument("--arms", nargs="+", default=["score", "augmented"])
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.root
    pilot = root / "augmentation" / "selection.json"
    audit = root / "augmentation-overlap.json"
    samples, codec = panel(root / "compound.npz", pilot, audit, args.count, args.limit)
    result = {
        "version": VERSION,
        "seed": SEED,
        "count": len(samples),
        "limit": args.limit,
        "pilot": sha(pilot),
        "audit": sha(audit),
        "baseline": args.arms[0],
        "models": {},
    }
    baseline = None
    for arm in args.arms:
        path = root / arm / "best.pt"
        model, decoder, run, step = checkpoint(path)
        if (
            type(decoder) is not sc.ScoreCodec
            or model.profile
            or model.onsets
            or not run["references"]
            or decoder.vocab != codec.vocab
            or args.limit > model.context
            or arm in result["models"]
        ):
            raise ValueError("Use distinct ordinary Score checkpoints")
        rows = {}
        for i, (key, example) in enumerate(samples.items(), 1):
            rows[key] = trial(model, *example)
            if i % 16 == 0:
                print(arm, i, flush=True)
        report = summary(rows, baseline)
        if baseline is None:
            baseline = rows
        result["models"][arm] = {
            "step": step,
            "weights": sha(path),
            "summary": report,
            "songs": rows,
        }
        print(arm, report, flush=True)
        del model
    write(args.out, result)


if __name__ == "__main__":
    main()
