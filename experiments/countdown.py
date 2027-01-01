"""Causal effects of the score countdown on note duration.

Select the first newly written pitched note in the last bar and the same
kind of note 16 bars earlier. Both bars share the same metrical phase.
At each location, change only the countdown embeddings for the consumed
events in that bar. Keep the score, plan, outline, meter, reference links
and true position, pitch and velocity fixed.

Compare the conditional probability of a duration of at least one notated
beat. This is a local effect, not a measure of an entire generated ending.
Replay a single patched attention head or MLP at the query on the short-
countdown trajectory with the long-countdown history. A held-back half
estimates the effect of one component selected on the first half.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import write
from experiments.metrics import bootstrap_delta
from experiments.pitch_trace import final_attention
from experiments.score_panel import checkpoint
from src import score_codec as sc


def pair(rows):
    if rows[-1, sc.KIND] != sc.EOS or rows[0, sc.KIND] != sc.BOS:
        return None
    bars = np.flatnonzero(rows[:, sc.KIND] == sc.BAR)
    if len(bars) < 24:
        return None
    if rows[bars[-1], sc.A] != rows[bars[-17], sc.A]:
        return None
    notes = (rows[:, sc.KIND] == sc.NOTE) & (rows[:, sc.PROGRAM] != sc.DRUM)
    points = {}
    for key, offset in (("final", 1), ("interior", 17)):
        start = int(bars[-offset])
        end = int(bars[-offset + 1]) if offset > 1 else len(rows) - 1
        found = np.flatnonzero(notes[start:end])
        if not len(found):
            return None
        q = int(found[0]) + start
        if (
            rows[q - 1, sc.KIND] != sc.TRACK
            or rows[q - 1, sc.B] != sc.NEW
            or not np.all(rows[start:q, sc.LEFT] == offset)
        ):
            raise ValueError("Invalid track or countdown")
        points[key] = (start, q)
    return points


def ticks(codec):
    names = {i: k for k, i in codec.vocab.items()}
    out = []
    for token in codec.durations[1:]:
        n, i, res = map(int, names[token].split("_")[1].split("."))
        if res != 4:
            raise ValueError("Expected durations in four steps per beat")
        out.append(n * res + i)
    return torch.tensor(out)


def hidden_pair(model, rows):
    # The backbone can be either an HF or a score-position Llama. Capture
    # only each layer's last input, not a full sequence of hidden states.
    states = []

    def store(module, inputs):
        states.append(inputs[0][:, -1].clone())

    inputs = model.contextualize(rows)
    bb = model.backbone
    handles = [m.register_forward_pre_hook(store) for m in bb.layers]
    try:
        result = model.decode_embeddings(inputs, rows, cache=True)
    finally:
        for handle in handles:
            handle.remove()
    index = torch.tensor([rows.shape[1] - 1], device=rows.device)
    if model.rotary == "token":
        positions = bb.rotary_emb(inputs, index[None])
    else:
        positions = bb.rotary_emb(inputs[:1, -1:], index, rows[:1, -1:])
    return result, positions, states


def variants(model, rows, *, record=None, prefix=None, final_cache=None):
    """Restore a query component from trajectory 0 into trajectory 1.

    Both paths must have the same query position and rotary coordinates.
    """
    result, positions, states = hidden_pair(model, rows)
    if prefix is not None:
        prefix(result.last_hidden_state)
    # First two rows are reference trajectories, third restores only the
    # query's input. Every further intervention starts in row 1's context.
    h = torch.cat([states[0], states[0][:1]])
    keys = ["last", "far", "query"]
    error = 0.0
    for i, layer in enumerate(model.backbone.layers):
        actual = states[i]
        error = max(error, float((h[:2] - actual).abs().max()))
        h = torch.cat([actual, h[2:]])
        cache = result.past_key_values.layers[i]
        output, weights = final_attention(layer, h, cache, positions)
        if record is not None:
            record(i, weights)
        heads = output.size(1)
        altered = torch.where(
            torch.eye(heads, dtype=torch.bool, device=rows.device)[..., None],
            output[0],
            output[1],
        )
        keys.extend(f"{i + 1}.{j + 1}" for j in range(heads))
        keys.extend((f"{i + 1}:attention", f"{i + 1}:mlp"))
        a = layer.self_attn.o_proj(torch.cat([output, altered, output[:1]]).flatten(1))
        residual = torch.cat([h, h[1:2].expand(heads + 1, -1)]) + a
        mlp = layer.mlp(layer.post_attention_layernorm(residual))
        h = torch.cat([residual + mlp, residual[1:2] + mlp[:1]])
    h = model.backbone.norm(h)
    error = max(error, float((h[:2] - result.last_hidden_state[:, -1]).abs().max()))
    if not np.isfinite(error) or error > 0.001:
        raise ValueError(f"Last-query replay diverged by {error:.6g}")
    if final_cache is not None:
        final_cache(result.past_key_values, states[0])
    return h, keys, error


@torch.inference_mode()
def measure(model, raw, start, q, lengths):
    if model.training:
        raise ValueError("Use an evaluation checkpoint")
    rows = torch.as_tensor(raw[:q], dtype=torch.long).repeat(2, 1, 1)
    rows[0, start:, sc.LEFT] = 1
    rows[1, start:, sc.LEFT] = 17
    y = torch.as_tensor(raw[q], dtype=torch.long)
    h, keys, error = variants(model, rows)
    state = model.project(h)
    for i, value in enumerate(model._ids(y)[:4]):
        state, logits = model.attribute_step(state, i, value.expand(len(h)))
        if i == 0 and model.onsets:
            from src.score_onsets import remaining

            left = remaining(torch.as_tensor(raw, dtype=torch.long)[None])[0, q]
            state = model.onsets(state, left)
    if model.echo:
        logits = model.echo.query(logits, state, rows[0], y, sc.DURATION)
    probs = logits.softmax(-1)
    holds = probs[:, lengths >= 4].sum(-1)
    return {
        "query": q,
        "bar": int(y[sc.MEASURE]),
        "instrument": int(y[sc.PROGRAM] - 2),
        "observed": float(lengths[y[sc.DURATION] - 1] / 4),
        "expected": (probs[:2] @ (lengths / 4)).tolist(),
        "max_error": error,
        "hold": dict(zip(keys, holds.tolist(), strict=True)),
    }


def summarize(trials):
    ids = list(trials)
    a, b = ids[: len(ids) // 2], ids[len(ids) // 2 :]

    def values(ids, place, variant):
        return {k: {"p": trials[k][place]["hold"][variant]} for k in ids}

    def mean(ids, place, variant):
        return float(np.mean([d["p"] for d in values(ids, place, variant).values()]))

    def effect(ids, place, v):
        return mean(ids, place, v) - mean(ids, place, "far")

    names = list(trials[ids[0]]["final"]["hold"])
    discovery = {
        v: effect(a, "final", v) for v in names if "." in v or v.endswith(":mlp")
    }
    selected = max(discovery, key=discovery.get)
    result = {}
    for loc in ("final", "interior"):
        result[loc] = {}
        for variant in ["far", "last", "query", selected]:
            result[loc][variant] = {
                "mean": mean(b, loc, variant),
                "paired": bootstrap_delta(
                    values(b, loc, "far"), values(b, loc, variant), "p"
                ),
            }
    return {
        "songs": len(ids),
        "selected": selected,
        "discovery": discovery,
        "held_back": result,
        "error": max(x["max_error"] for t in trials.values() for x in t.values()),
    }


def trials(cache, overlap, codec, model, references, count):
    with np.load(cache, allow_pickle=False) as data:
        if codec.vocab != json.loads(str(data["vocab"])):
            raise ValueError("Incompatible event vocabulary")
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    excluded = {
        int(k)
        for k, v in json.loads(overlap.read_text())["8"]["records"].items()
        if v["matches"]
    }
    lengths = ticks(codec)
    records = {}
    for j in np.random.default_rng(763).permutation(len(songs)):
        if j in excluded:
            continue
        x = next(codec.windows(songs[j], model.context, references=references))
        points = pair(x)
        if not points:
            continue
        records[str(j)] = {
            key: measure(model, x, start, q, lengths)
            for key, (start, q) in points.items()
        }
        if len(records) % 8 == 0:
            print(len(records), j, flush=True)
        if len(records) >= count:
            break
    if len(records) < count:
        raise ValueError("Insufficient matched validation songs")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument(
        "--overlap", type=Path, default=Path("data/research/validation-overlap.json")
    )
    args = parser.parse_args()
    if args.count < 4 or args.count % 2:
        parser.error("Choose an even number of songs, at least four")
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, cfg, step = checkpoint(args.weights)
    songs = trials(
        args.cache, args.overlap, codec, model, cfg["references"], args.count
    )
    report = summarize(songs)
    write(
        args.out, {"weights": digest, "step": step, "songs": songs, "summary": report}
    )
    print(report["selected"], report["error"])
    for key, data in report["held_back"].items():
        print(key, {k: round(v["mean"], 4) for k, v in data.items()})


if __name__ == "__main__":
    main()
