"""Probe communication across newly written instruments at a shared onset.

Select one validation query per song, the first note of a new pitched part.
Change one earlier instrument's note at that onset by one semitone. As a
location control change the same pitch, at the same onset, for that same
instrument in a different bar. Do not select trials using the target pitch.
Hold the predicted instrument and position fixed and let the pitch head
predict. Measure total variation over the entire pitch distribution.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import write
from experiments.countdown import variants
from experiments.metrics import bootstrap_delta
from experiments.part_intervention import examples
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src import score_vertical as sv


def candidates(rows):
    """Single notes at the shared onset so either change respects chord order.

    An earlier edit must not change the sound of any later reference in the
    prefix. The immediately preceding part cannot have been retrieved yet.
    """
    previous = {}
    retrieved = set()
    starts = np.flatnonzero(rows[:, sc.KIND] == sc.TRACK)
    last = {}
    for i, end in zip(starts.tolist(), [*starts[1:].tolist(), len(rows)]):
        header = rows[i]
        pg, bar = int(header[sc.A]), int(header[sc.MEASURE])
        if pg == sc.DRUM or header[sc.B] != sc.NEW:
            retrieved.add(int(header[sc.LINK]))
            last = {}
            continue
        query = i + 1
        if query >= end or rows[query, sc.KIND] != sc.NOTE:
            continue
        onset = int(rows[query, sc.A])
        if onset in last:
            source, earlier = last[onset]
            src = rows[source]
            if (
                src[sc.MEASURE] == bar
                and earlier is not None
                and int(rows[earlier, sc.LINK]) not in retrieved
            ):
                distance = bar - int(rows[earlier, sc.MEASURE])
                if 2 <= distance <= 32:
                    yield {
                        "query": query,
                        "source": source,
                        "control": earlier,
                        "separation": distance,
                        "bar": bar,
                        "onset": onset,
                        "source_pitch": int(src[sc.B]),
                        "source_program": int(src[sc.PROGRAM]),
                        "target_program": pg,
                    }
        last = {}
        for j in range(query, end):
            if rows[j, sc.KIND] != sc.NOTE:
                break
            pos, pitch = int(rows[j, sc.A]), int(rows[j, sc.B])
            if (
                not 1 < pitch < sc.PITCHES
                or (j > query and pos == rows[j - 1, sc.A])
                or (
                    j + 1 < end
                    and rows[j + 1, sc.KIND] == sc.NOTE
                    and pos == rows[j + 1, sc.A]
                )
            ):
                continue
            key = pg, pos, pitch
            last[pos] = j, previous.get(key)
            previous[key] = j


def predict(model, hidden, target, *, masks=None, temperature=1.0, prefix=None):
    if model.onsets:
        raise ValueError("This pitch probe needs a model without onset commitments")
    state = model.project(hidden)
    for i, value in enumerate(model._ids(target)[:2]):
        state, logits = model.attribute_step(state, i, value.expand(len(hidden)))
    if model.echo:
        if prefix is None:
            raise ValueError("Supply the response instrument's earlier music")
        logits = model.echo.query(logits, state, prefix, target, sc.B)
    if model.vertical:
        if masks is None:
            raise ValueError("Supply the intervention's sounding context")
        logits = model.vertical(logits, state, masks)
    return (logits[..., : sc.PITCHES].float() / temperature).softmax(-1)


@torch.inference_mode()
def measure(model, raw, trial, delta):
    if model.training or delta not in (-1, 1):
        raise ValueError("Use an evaluation model and a one-semitone change")
    t = trial["query"]
    prefix = torch.tensor(raw[:t], dtype=torch.long)
    y = torch.tensor(raw[t], dtype=torch.long)
    source, control = trial["source"], trial["control"]
    if (
        prefix[source, [sc.A, sc.B, sc.PROGRAM]]
        != prefix[control, [sc.A, sc.B, sc.PROGRAM]]
    ).any():
        raise ValueError("Control must match the note, onset and program")
    rows = prefix.repeat(2, 1, 1)
    rows[1, source, sc.B] += delta
    attention = {}

    def record(layer, weights):
        for j, pair in enumerate(weights[0, :, [source, control]].tolist()):
            attention[f"{layer + 1}.{j + 1}"] = pair

    h, keys, error = variants(model, rows, record=record)
    names = ["clean", "edited", *keys[2:], "control"]
    other = prefix[None].clone()
    other[0, control, sc.B] += delta
    extra = model.hidden(other)[:, -1]
    masks = None
    states = torch.cat([h, extra])
    if model.vertical:
        # All patched queries remain on the edited trajectory. Include two
        # extra tests that change or restore only the vertical head's inputs.
        pair = sv.query_context(rows, y)
        masks = torch.cat(
            [pair[:1], pair[1:].expand(len(h) - 1, -1), pair[:1], pair.flip(0)]
        )
        states = torch.cat([states, h[:2]])
        names.extend(["vertical_only", "vertical_restored"])
    probs = predict(model, states, y, masks=masks, prefix=prefix)
    tv = (probs - probs[:1]).abs().sum(1) / 2
    truth = probs[:, int(y[sc.B]) - 1]
    return {
        **trial,
        "delta": delta,
        "target": int(y[sc.B]),
        "max_error": error,
        "variation": dict(zip(names, tv.tolist(), strict=True)),
        "p_target": dict(zip(names, truth.tolist(), strict=True)),
        "attention": attention,
    }


def summarize(trials):
    ids = list(trials)
    if len(ids) < 2:
        raise ValueError("Need both discovery and evaluation songs")
    a, b = ids[: len(ids) // 2], ids[len(ids) // 2 :]

    def sample(ids, k, field="variation"):
        return {key: {"x": trials[key][field][k]} for key in ids}

    def recovery(ids, k):
        return np.mean(
            [
                trials[key]["variation"]["edited"] - trials[key]["variation"][k]
                for key in ids
            ]
        ).item()

    heads = trials[a[0]]["attention"]
    discovery = {k: recovery(a, k) for k in heads}
    best = max(discovery, key=discovery.get)
    held = {}
    extra = [k for k in trials[a[0]]["variation"] if k.startswith("vertical_")]
    for k in ("clean", "control", "edited", "query", best, *extra):
        held[k] = {}
        for field in ("variation", "p_target"):
            values = sample(b, k, field)
            held[k][field] = {
                "mean": np.mean([r["x"] for r in values.values()]).item(),
                "vs_edit": bootstrap_delta(sample(b, "edited", field), values, "x"),
            }
    return {
        "songs": len(ids),
        "selected": best,
        "discovery": discovery,
        "held_back": held,
        "attention": np.mean(
            [trials[k]["attention"][best] for k in b], axis=0
        ).tolist(),
        "max_error": max(t["max_error"] for t in trials.values()),
    }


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
    trials = {}
    for j, rows, trial in examples(
        args.cache,
        codec,
        args.overlap,
        model.context,
        args.count,
        find=candidates,
        references=run["references"],
    ):
        delta = int(np.random.default_rng(1408 + int(j)).choice([-1, 1]))
        trials[j] = measure(model, rows, trial, delta)
        if len(trials) % 16 == 0:
            print(len(trials), j, flush=True)
    stats = summarize(trials)
    write(
        args.out, {"weights": digest, "step": step, "summary": stats, "songs": trials}
    )
    print(stats["selected"], stats["attention"], stats["max_error"])
    for key, row in stats["held_back"].items():
        print(key, row["variation"], row["p_target"]["mean"])


if __name__ == "__main__":
    main()
