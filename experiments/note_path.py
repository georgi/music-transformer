"""Interchange a single cached key or value at the last query in either direction.

The head, songs and edits come from the distant-note study. No new search.
The recipient keeps all of its other activations and all preceding tokens.
Replacing one value leaves the query, keys and attention weights unchanged
at the selected layer. Only the current position is recomputed downstream.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.countdown import hidden_pair
from experiments.ensemble import predict
from experiments.metrics import bootstrap_delta
from experiments.pitch_trace import final_attention
from experiments.score_panel import checkpoint
from src import score_codec as sc

VERSION = 1
MODES = ("unchanged", "value", "key", "both", "other_positions", "other_heads", "head")
PATHS = ("insert", "restore")


def interchange(layer, states, cache, pos, j, t):
    """Make alternatives for clean and edited recipients from exactly two paths."""
    outputs, weights = final_attention(layer, states, cache, pos)
    if len(states) != 2 or not (
        0 <= t < weights.size(-1) - 1 and 0 <= j < weights.size(1)
    ):
        raise ValueError("Choose one earlier note and an existing head")
    values = cache.values
    vec = values[:, :, t]
    change = vec.flip(0) - vec
    # Recompute the attention softmax for the key patch. The selected key
    # uses the same rotary position on both sides.
    own = cache.keys
    new = own.clone()
    new[:, j, t] = own[:, j, t].flip(0)
    altered = SimpleNamespace(keys=new, values=values)
    key, p_key = final_attention(layer, states, altered, pos)
    delta = weights[:, :, t, None] * change
    patched = outputs[:, None].expand(-1, len(MODES), -1, -1).clone()
    patched[:, 1, j] += delta[:, j]
    patched[:, 2, j] = key[:, j]
    patched[:, 3, j] = key[:, j] + p_key[:, j, t, None] * change[:, j]
    # Keep this value but replace all other values, including the query's.
    swapped = (weights[:, j, None] @ values[:, j].flip(0)).squeeze(1)
    patched[:, 4, j] = swapped - delta[:, j]
    # At this same source, replace all values except this head's.
    patched[:, 5] += delta
    patched[:, 5, j] = outputs[:, j]
    patched[:, 6, j] = outputs[:, j].flip(0)
    return patched, weights[:, j, t], p_key[:, j, t]


@torch.inference_mode()
def trace(model, rows, selected, source):
    """Reference trajectories occupy the first two rows in final_attention."""
    if model.training or model.rotary != "token" or rows.size(0) != 2:
        raise ValueError("Supply two histories to an evaluated token-position model")
    layer, j = [int(k) - 1 for k in selected.split(".")]
    layers = model.backbone.layers
    if not 0 <= layer < len(layers):
        raise ValueError("Head belongs to another model")
    clean, pos, states = hidden_pair(model, rows)
    cache = clean.past_key_values.layers
    patch, p, q = interchange(
        layers[layer], states[layer], cache[layer], pos, j, source
    )
    trajectories = []
    for recipient in range(2):
        h = states[layer][recipient].expand(len(MODES), -1)
        heads = patch[recipient]
        for i in range(layer, len(layers)):
            block = layers[i]
            if i > layer:
                # Extra queries in final_attention share cached history 1.
                # Use the recipient history even when inserting into clean.
                kv = cache[i]
                shared = SimpleNamespace(
                    keys=kv.keys[recipient : recipient + 1].expand(2, -1, -1, -1),
                    values=kv.values[recipient : recipient + 1].expand(2, -1, -1, -1),
                )
                all_h = torch.cat([states[i][recipient].expand(2, -1), h])
                heads = final_attention(block, all_h, shared, pos)[0][2:]
            r = h + block.self_attn.o_proj(heads.flatten(1))
            h = r + block.mlp(block.post_attention_layernorm(r))
        trajectories.append(model.backbone.norm(h))
    out = torch.stack(trajectories)
    original = clean.last_hidden_state[:, -1]
    torch.testing.assert_close(out[:, 0], original, atol=2e-4, rtol=2e-4)
    return out, p, q, float((out[:, 0] - original).abs().max())


@torch.inference_mode()
def exchange(model, raw, trial, selected):
    """Interchange one old note at a specified head and query in both directions."""
    t, s = trial["query"], trial["source"]
    digest = hashlib.sha256(raw[: t + 1].tobytes()).hexdigest()
    if digest != trial["rows_sha256"]:
        raise ValueError("Distant-note trial changed")
    x = torch.as_tensor(raw[: t + 1], dtype=torch.long, device=model.a_start.device)
    if not (
        0 <= s < t < len(x)
        and int(x[t, sc.KIND]) == int(x[s, sc.KIND]) == sc.NOTE
        and trial["delta"] in (-1, 1)
        and 1 <= int(x[s, sc.B]) + trial["delta"] <= sc.PITCHES
    ):
        raise ValueError("Invalid source, pitch edit or query")
    rows = x[:-1].repeat(2, 1, 1)
    rows[1, s, sc.B] += trial["delta"]
    hidden, p, q, error = trace(model, rows, selected, s)
    probs = predict(model, hidden.flatten(0, 1), x[-1]).reshape(2, len(MODES), -1)
    start = int(x[s, sc.B]) - 1
    result = {
        "rows_sha256": digest,
        "max_error": error,
        "attention": p.tolist(),
        "swapped": q.tolist(),
        "lag": trial["source_lag"],
    }
    for k, data in {
        "original": probs[:, :, start],
        "changed": probs[:, :, start + trial["delta"]],
        "observed": probs[:, :, int(x[-1, sc.B]) - 1],
        "tv": (probs - probs[0, 0]).abs().sum(-1) / 2,
    }.items():
        for path, v in zip(PATHS, data.tolist(), strict=True):
            for name, value in zip(MODES, v, strict=True):
                result.setdefault(path, {}).setdefault(name, {})[k] = value
    return result


def measure(model, raw, trial, selected):
    result = exchange(model, raw, trial, selected)
    # Both endpoints and the previously measured whole-head restoration
    # must agree. Neither the attention grid nor its winner can change.
    for k in result["insert"]["unchanged"]:
        old = trial["scores"][k]
        np.testing.assert_allclose(
            [
                result["insert"]["unchanged"][k],
                result["restore"]["unchanged"][k],
                result["restore"]["head"][k],
            ],
            [old["clean"], old["edited"], old[selected]],
            atol=2e-4,
            rtol=0,
        )
    return result


def summarize(trials):
    results = {
        "n": len(trials),
        "max_error": max(d["max_error"] for d in trials.values()),
    }
    for i, path in enumerate(PATHS):
        baseline = {k: t[path]["unchanged"] for k, t in trials.items()}
        route = {}
        for mode in MODES:
            data = {k: t[path][mode] for k, t in trials.items()}
            route[mode] = {
                key: {
                    "mean": float(np.mean([d[key] for d in data.values()])),
                    "delta": bootstrap_delta(baseline, data, key),
                }
                for key in next(iter(data.values()))
            }
        results[path] = route
        results[path + "_attention"] = [
            float(np.mean([t[k][i] for t in trials.values()]))
            for k in ("attention", "swapped")
        ]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    probe = read(args.probe)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if (
        model.rotary != "token"
        or model.onsets
        or model.profile
        or model.outline
        or model.vertical
        or model.pointer
        or not run["references"]
        or sha(args.weights) != digest
        or probe["weights"] != digest
        or probe["version"] != 1
        or probe["device"] != args.device
    ):
        parser.error(
            "Use an unchanged distant-note study with the same weights and device"
        )
    model.to(args.device)
    with np.load(args.cache, allow_pickle=False) as d:
        if codec.vocab != json.loads(str(d["vocab"])):
            raise ValueError("Vocabulary mismatch")
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    meta = probe["summary"]
    selected = meta["selected"]
    held = list(probe["songs"])[meta["discovery"] :]
    if len(held) != meta["held"] or meta["held"] != meta["discovery"]:
        raise ValueError("Unexpected validation partition")
    trials = {}
    for key in held:
        rows = next(codec.windows(songs[int(key)], model.context))
        trials[key] = measure(model, rows, probe["songs"][key], selected)
        if len(trials) % 8 == 0:
            print(len(trials), key, flush=True)
    result = summarize(trials)
    write(
        args.out,
        {
            "step": step,
            "version": VERSION,
            "weights": digest,
            "device": args.device,
            "probe": sha(args.probe),
            "selected": selected,
            "summary": result,
            "songs": trials,
        },
    )
    for path in PATHS:
        for name, val in result[path].items():
            print(path, name, *(round(v["mean"], 5) for v in val.values()))


if __name__ == "__main__":
    main()
