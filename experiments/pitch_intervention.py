"""Counterfactual recall of a pitch from a distant, matching musical cue.

Select one naturally repeated eight-event cue per eligible validation song.
The same next note must also occur elsewhere under a different cue. Transpose
that single historical note by one semitone, at the matching occurrence or at
the control occurrence. Keep the current cue, position and program fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.metrics import bootstrap_delta
from src.compound_codec import model_rows
from src.event_data import normalize

CONDITIONS = (
    "original",
    "source_changed",
    "control_changed",
    "source_changed_head_restored",
)


def choose(x, model, seed, *, width=8, distance=8):
    """The query and the two earlier continuations must be nonoverlapping."""
    x = np.ascontiguousarray(x, dtype=np.int16)
    bars = (x[:, 0] == model.bar).cumsum()
    pitches = set(model.fields[3]) - {
        p for p, d in zip(model.fields[3], model.drum_pitches.tolist()) if d
    }
    keybytes = x.tobytes()
    size = x.strides[0]
    history = {}
    seen = {}
    candidates = []
    events = x[:, 0].tolist()
    programs = x[:, 2].tolist()
    for i in range(width, len(x)):
        cue = keybytes[(i - width) * size : i * size]
        prev = history.setdefault(cue, [])
        if events[i] == model.note and programs[i] != model.drum:
            note = keybytes[i * size : (i + 1) * size]
            identical = seen.setdefault(note, [])
            if len(prev) == 1 and len(identical) >= 2:
                source = prev[0]
                if (
                    bars[i] - bars[source] >= distance
                    and source in identical
                    and i - source > width
                ):
                    options = [
                        j
                        for j in identical
                        if abs(j - source) > width
                        and i - j > width
                        and bars[i] - bars[j] >= distance
                    ]
                    if options:
                        control = min(options, key=lambda j: abs(j - source))
                        for semitone in (1, -1):
                            pitch = int(x[i, 3]) + semitone
                            if pitch not in pitches:
                                continue
                            # Do not create a duplicate in the modified chord.
                            if any(
                                (
                                    (bars == bars[j])
                                    & (x[:, 1] == x[j, 1])
                                    & (x[:, 2] == x[j, 2])
                                    & (x[:, 3] == pitch)
                                ).any()
                                for j in (source, control)
                            ):
                                continue
                            candidates.append((i, source, control, pitch))
            identical.append(i)
        prev.append(i)
    if not candidates:
        return None
    t, source, control, pitch = candidates[
        int(np.random.default_rng(seed).integers(len(candidates)))
    ]
    return {
        "query": t,
        "source": source,
        "control": control,
        "altered_pitch": pitch,
        "original_pitch": int(x[t, 3]),
        "distance": int(bars[t] - bars[source]),
        "control_distance": int(bars[t] - bars[control]),
        "candidates": len(candidates),
    }


@torch.inference_mode()
def measure(model, rows, example, layer=7, head=2):
    if not 1 <= layer <= len(model.backbone.layers):
        raise ValueError("Layer index must identify a layer, counting from one")
    attn = model.backbone.layers[layer - 1].self_attn
    if not 1 <= head <= attn.o_proj.in_features // attn.head_dim:
        raise ValueError("Head index must identify a head, counting from one")
    t = example["query"]
    x = rows[:t][None].repeat(4, 1, 1)
    pitch = example["altered_pitch"]
    x[[1, 3], example["source"], 3] = pitch
    x[2, example["control"], 3] = pitch
    target = rows[t].expand(4, -1)
    emb = model._embed(x)
    if model.form:
        emb = model.form(emb, x[..., 0])
    sl = slice((head - 1) * attn.head_dim, head * attn.head_dim)

    def restore(mod, args):
        y = args[0].clone()
        y[3, -1, sl] = y[0, -1, sl]
        return (y,)

    hook = attn.o_proj.register_forward_pre_hook(restore)
    try:
        h = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1]
    finally:
        hook.remove()
    # Pitch is the third attribute. Condition only on the correct current
    # position and program. Both inputs are unchanged in every intervention.
    state = model.project(h)
    for i in range(2):
        state = model.updates[i](state, model.attribute(target[:, i + 1]))
    logits = model.heads[2](state)
    probs = logits.softmax(-1)
    a, b = model.labels[3, example["original_pitch"]], model.labels[3, pitch]
    return {
        name: {
            "original": float(probs[i, a]),
            "altered": float(probs[i, b]),
            "log_odds": float(logits[i, b] - logits[i, a]),
        }
        for i, name in enumerate(CONDITIONS)
    }


def summarize(output):
    rows = {k: v["data"] for k, v in output.items()}
    keys = ("original", "altered", "log_odds")
    summary = {}
    for mode in CONDITIONS:
        current = {k: t[mode] for k, t in rows.items()}
        baseline = {k: t["original"] for k, t in rows.items()}
        summary[mode] = {
            key: {
                "mean": float(np.mean([v[key] for v in current.values()])),
                "change": bootstrap_delta(baseline, current, key),
            }
            for key in keys
        }
    donor = {k: v["source_changed"] for k, v in rows.items()}
    control = {k: v["control_changed"] for k, v in rows.items()}
    restored = {k: v["source_changed_head_restored"] for k, v in rows.items()}
    summary["donor_vs_control"] = {
        key: bootstrap_delta(control, donor, key) for key in keys
    }
    summary["restoration"] = {
        key: bootstrap_delta(donor, restored, key) for key in keys
    }
    return summary


def validation_trials(model, vocab, cache, overlap, view, limit):
    """Reuse the same natural cue selection across activation experiments."""
    with np.load(cache, allow_pickle=False) as d:
        assert json.loads(str(d["vocab"])) == vocab
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    excluded = {
        int(k)
        for k, v in json.loads(overlap.read_text())["8"]["records"].items()
        if v["matches"]
    }
    excluded.update(np.random.default_rng(20261214).permutation(len(songs))[:96])
    for idx in np.random.default_rng(83290).permutation(len(songs)):
        if idx in excluded:
            continue
        song = songs[idx]
        body = normalize(song[model_rows(song, vocab)], vocab, view)[: limit - 1]
        rows = np.vstack(([model.bos] + [model.pad] * 5, body))
        selected = choose(rows, model, 6098 + int(idx))
        if not selected:
            continue
        yield idx, rows, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument(
        "--overlap", type=Path, default=Path("data/research/validation-overlap.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/research/activation/pitch-patch.json")
    )
    parser.add_argument(
        "--view", choices=("original", "unique", "ordered"), default="original"
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--layer", type=int, default=7)
    parser.add_argument("--head", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    entries = {}
    for idx, rows, selected in validation_trials(
        model, vocab, args.cache, args.overlap, args.view, args.limit
    ):
        data = measure(
            model, torch.tensor(rows, dtype=torch.long), selected, args.layer, args.head
        )
        entries[str(idx)] = {"trial": selected, "data": data}
        if len(entries) % 8 == 0:
            print(len(entries), idx, flush=True)
        if len(entries) >= args.count:
            break
    if not entries:
        raise ValueError("No matching validation prefixes")
    result = {
        "sha256": sha(args.weights),
        "layer": args.layer,
        "head": args.head,
        "songs": len(entries),
        "summary": summarize(entries),
        "entries": entries,
    }
    args.out.write_text(json.dumps(result, allow_nan=False))
    for mode in CONDITIONS:
        print(
            mode,
            [
                round(result["summary"][mode][k]["mean"], 4)
                for k in ("original", "altered", "log_odds")
            ],
        )
    print("Source versus control", result["summary"]["donor_vs_control"]["original"])


if __name__ == "__main__":
    main()
