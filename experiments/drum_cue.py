"""Change only the last drum reference before the first pitched entrance.

The program and lag of the next player are both hidden. The original and
replacement drum parts must have legal canonical names at this position.
We keep both programs and the number of input rows in the percussion
stream fixed. No future-derived plan or sampled outline is supplied.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments import entry, part_cue
from experiments.arranger_panel import load_arranger
from experiments.colab import sha
from experiments.compare import read, write
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src.score_sampling import latest_lags

VERSION = 1
FIELDS = ("lag", "alt", "new", "far")


def first(raw):
    bars, q, gap = entry.entrances(raw)
    previous = raw[q - 1]
    candidate = (
        gap
        & (previous[:, sc.KIND] == sc.TRACK)
        & (previous[:, sc.A] == sc.DRUM)
        & (previous[:, sc.B] >= sc.NEW + 8)
    )
    if not candidate.any():
        return None
    meters, palette, _, roots = entry.structure(raw)
    drums = np.flatnonzero(
        (raw[:, sc.KIND] == sc.TRACK)
        & (raw[:, sc.A] == sc.DRUM)
        & (raw[:, sc.MEASURE] <= 64)
    )
    history = {
        (int(raw[i, sc.MEASURE]), sc.DRUM, int(meters[raw[i, sc.MEASURE] - 1])): int(
            raw[i, sc.LINK] or i
        )
        for i in drums
    }
    for t, j in zip(bars[candidate].tolist(), q[candidate].tolist(), strict=True):
        i = j - 1
        lag = int(raw[i, sc.B]) - sc.NEW
        old = latest_lags(history, t + 1, sc.DRUM, int(meters[t]))
        if old[lag] != lag:
            raise ValueError("Noncanonical drum reference")
        near = next((k for k in range(1, 8) if old[k] == k), None)
        if near is None:
            continue
        legal, _ = entry.choices(np.array([t]), meters, roots)
        if not legal[0, :, lag].any():
            continue
        return {
            "source": i,
            "bar": t + 1,
            "leader": sc.DRUM,
            "lag": lag,
            "alternative": near,
            "root": history[t + 1 - near, sc.DRUM, int(meters[t])],
            "palette": palette.tolist(),
            "options": [np.flatnonzero(m).tolist() for m in legal[0]],
        }
    return None


def examples(cache, overlap, codec, context, count):
    if count <= 0 or count % 2:
        raise ValueError("Use two equal groups of songs")
    used = 0
    for sid, raw in part_cue.songs(cache, overlap, codec, context):
        trial = first(raw)
        if trial is None:
            continue
        trial["held"] = used >= count // 2
        yield sid, raw, trial
        used += 1
        if used == count:
            return
    raise ValueError(f"Only {used} songs had a suitable choice of drum cue")


@torch.inference_mode()
def marginal(model, states, trial):
    """Sum P(program) times P(lag given program) over pitched choices."""
    device = states.device
    pg = torch.tensor(trial["palette"], device=device, dtype=torch.long)
    mask = torch.zeros((len(pg), sc.MAX_LAG + 1), device=device, dtype=torch.bool)
    for i, ids in enumerate(trial["options"]):
        mask[i, ids] = True
    if not mask[:, 0].all() or not (pg > sc.DRUM).all():
        raise ValueError("Invalid pitched palette or reference domain")
    kind = torch.full((len(states),), sc.TRACK, dtype=torch.long, device=device)
    prefix, pg_scores = model.attribute_step(model.project(states), 0, kind)
    p = pg_scores[:, pg - 1].float().softmax(-1)
    h = prefix[:, None].expand(-1, len(pg), -1)
    token = (pg + model.a_start[sc.TRACK])[None].expand(len(states), -1)
    _, b = model.attribute_step(h, 1, token)
    conditional = (
        b[..., : sc.MAX_LAG + 1].float().masked_fill(~mask, -torch.inf).softmax(-1)
    )
    return (p[..., None] * conditional).sum(1)


@torch.inference_mode()
def measure(model, raw, trial, arranger=False):
    histories = part_cue.histories(raw, trial, arranger)
    x = torch.tensor(histories, dtype=torch.long, device=model.a_start.device)
    modes, states, error = part_cue.interventions(model, x)
    probs = marginal(model, states, trial)
    lag, alt = trial["lag"], trial["alternative"]
    values = torch.stack(
        (probs[:, lag], probs[:, alt], probs[:, 0], probs[:, 8:].sum(1)), 1
    )
    return {
        "trial": trial,
        "error": error,
        "observed": int(raw[trial["source"] + 1, sc.B]) - sc.NEW,
        "choices": {
            m: dict(zip(FIELDS, r, strict=True))
            for m, r in zip(modes, values.tolist(), strict=True)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--arranger", action="store_true")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    if args.arranger:
        model, codec, run, step, _ = load_arranger(args.weights)
    else:
        model, codec, run, step = checkpoint(args.weights)
    if (
        model.rotary != "token"
        or model.outline
        or model.profile
        or model.pointer
        or model.vertical
        or not run["references"]
        or sha(args.weights) != digest
    ):
        parser.error("Use a stable plain or arranger checkpoint")
    model.to(args.device)
    records = {}
    for sid, raw, t in examples(
        args.cache, args.overlap, codec, model.context, args.count
    ):
        records[sid] = measure(model, raw, t, args.arranger)
        if len(records) % 16 == 0:
            print(len(records), sid, flush=True)
    summary = part_cue.summarize(records, fields=FIELDS)
    summary["observed_far"] = sum(
        r["observed"] >= 8 for r in records.values() if r["trial"]["held"]
    )
    result = {
        "version": VERSION,
        "weights": digest,
        "step": step,
        "device": args.device,
        "arranger": args.arranger,
        "summary": summary,
        "songs": records,
    }
    if args.against:
        result["comparison"] = part_cue.compare(read(args.against), result)
    write(args.out, result)
    print(summary["selected"], summary["means"])


if __name__ == "__main__":
    main()
