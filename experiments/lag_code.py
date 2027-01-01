"""Transfer an eight-versus-sixteen-bar cue between unrelated pieces.

Use a mean difference of first-layer feed-forward outputs. Freeze this
direction on one set of songs and intervene on another set. Every pair of
prefixes differs only in the first pitched header of the current measure.
All trajectories use the same second program and set of legal choices.
"""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch

from experiments import part_cue
from experiments.arranger_panel import load_arranger
from experiments.colab import sha
from experiments.compare import read, write
from experiments.countdown import hidden_pair
from experiments.entry import entrances
from experiments.metrics import bootstrap_delta
from experiments.pitch_trace import final_attention
from experiments.score_panel import checkpoint, verify
from src import score_codec as sc
from src.score_arranger import verify_plan
from src.score_sampling import latest_lags

VERSION = 1
DELAYS = (8, 16)
SPARSE = (1, 8, 32, 128)
FIELDS = ("requested", "opposite", "retrieve", "to8", "to16")


def candidate(raw):
    """Choose programs and legal delays, without conditioning on a response."""
    t, q, gap = entrances(raw)
    usable = set(q[(t >= max(DELAYS)) & gap].tolist())
    if not usable:
        return None
    ids = np.flatnonzero(
        (raw[:, sc.KIND] == sc.TRACK)
        & (raw[:, sc.A] > sc.DRUM)
        & (raw[:, sc.MEASURE] <= 64)
    ).tolist()
    meters = raw[raw[:, sc.KIND] == sc.BAR, sc.A].tolist()
    history = {}
    for i, j in itertools.pairwise(ids):
        bar, pg, link = map(int, raw[i, [sc.MEASURE, sc.A, sc.LINK]])
        meter = meters[bar - 1]
        if i in usable and raw[j, sc.MEASURE] == bar:
            follower = int(raw[j, sc.A])
            options = latest_lags(history, bar, follower, meter)
            source = latest_lags(history, bar, pg, meter)
            if all(options[k] == k == source[k] for k in DELAYS):
                return {
                    "source": i,
                    "bar": bar,
                    "leader": pg,
                    "follower": follower,
                    "roots": [history[bar - k, pg, meter] for k in DELAYS],
                    "legal": [k for k, l in enumerate(options) if k == l],
                }
        history[bar, pg, meter] = link or i
    return None


def inputs(raw, trial, codec, arranger=False):
    from src.score_arranger import headers

    prefix = raw[: trial["source"] + 1]
    result = []
    for lag, root in zip(DELAYS, trial["roots"], strict=True):
        x = prefix.copy()
        n = int(np.sum((x[:, sc.KIND] == sc.NOTE) & (x[:, sc.LINK] == root)))
        if not n:
            raise ValueError("Empty donor part")
        x[-1, [sc.B, sc.LINK, sc.COUNT]] = sc.NEW + lag, root, n
        verify(x, codec)
        if arranger:
            x = headers(x)
            verify_plan(x, codec)
        result.append(x)
    return np.stack(result)


def examples(cache, overlap, codec, context, prior):
    for sid, raw in part_cue.songs(cache, overlap, codec, context):
        if sid in prior:
            continue
        trial = candidate(raw)
        if trial:
            yield sid, raw, trial


def response(layer, h, kv, positions):
    outputs = final_attention(layer, h, kv, positions)[0]
    return h + layer.self_attn.o_proj(outputs.flatten(1))


@torch.inference_mode()
def encode(model, rows):
    """Recover the intermediate channels before layer one's down projection."""
    if (
        model.training
        or rows.size(0) != 2
        or model.rotary != "token"
        or not torch.equal(rows[0, :-1], rows[1, :-1])
    ):
        raise ValueError("Expected paired histories differing only at the last header")
    result, pos, states = hidden_pair(model, rows)
    layer = model.backbone.layers[0]
    residual = response(layer, states[0], result.past_key_values.layers[0], pos)
    x = layer.post_attention_layernorm(residual)
    mlp = layer.mlp
    channels = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
    delta = channels[1] - channels[0]
    return delta, (result, pos, states, residual, channels)


@torch.inference_mode()
def direction(model, donors):
    """All selection uses the discovery set alone."""
    w = model.backbone.layers[0].mlp.down_proj.weight
    average = torch.stack(donors).double().mean(0).to(w)
    amplitudes = average.abs() * w.norm(dim=0)
    ids = amplitudes.argsort(descending=True)
    offsets = {"donor": w @ average}
    for size in SPARSE:
        idx = ids[:size]
        offsets[f"channels_{size}"] = w[:, idx] @ average[idx]
    v = offsets["donor"]
    if not torch.isfinite(v).all() or v.norm() < 1e-8:
        raise ValueError("No direction in discovery set")
    unit = v / v.norm()
    # Fix one independent random direction with identical length, exactly
    # perpendicular to the donor vector up to floating point error.
    rnd = torch.randn(len(v), generator=torch.Generator().manual_seed(18243)).to(v)
    rnd = rnd - rnd.dot(unit) * unit
    offsets["random"] = rnd * (v.norm() / rnd.norm())
    return offsets, ids


def swap_vectors(model, delta, offsets):
    w = model.backbone.layers[0].mlp.down_proj.weight
    own = w @ delta
    v = offsets["donor"]
    unit = v / v.norm()
    projection = unit * unit.dot(own)
    choices = {
        "original": torch.zeros_like(v),
        "whole": own,
        "component": projection,
        "remainder": own - projection,
        **offsets,
    }
    return choices, float(unit.dot(own) / own.norm().clamp_min(1e-8))


@torch.inference_mode()
def intervene(model, encoded, offsets):
    """Shift the last first-layer update and recompute all later layers."""
    delta, (result, pos, states, residual, channels) = encoded
    bb = model.backbone
    patches, cos = swap_vectors(model, delta, offsets)
    h = residual + bb.layers[0].mlp.down_proj(channels)
    changes = torch.stack(list(patches.values()))
    h = (h[None] + torch.stack([changes, -changes], dim=1)).flatten(0, 1)
    error = 0.0
    for i, layer in enumerate(bb.layers[1:], 1):
        error = max(error, float((h[:2] - states[i]).abs().max()))
        h = torch.cat([states[i], h[2:]])
        x = response(layer, h, result.past_key_values.layers[i], pos)
        h = x + layer.mlp(layer.post_attention_layernorm(x))
    output = bb.norm(h)
    error = max(
        error, float((output[:2] - result.last_hidden_state[:, -1]).abs().max())
    )
    if not np.isfinite(error) or error > 2e-4:
        raise ValueError(f"Different control readout {error}")
    return list(patches), output, error, cos


@torch.inference_mode()
def measure(model, trial, encoded, offsets):
    names, h, error, cos = intervene(model, encoded, offsets)
    p = part_cue.readout(model, h, trial).reshape(len(names), 2, -1)
    a, b = [trial["legal"].index(k) for k in DELAYS]
    choices = {}
    for mode, probs in zip(names, p, strict=True):
        left, right = probs.tolist()
        choices[mode] = {
            "requested": (left[b] + right[a]) / 2,
            "opposite": (left[a] + right[b]) / 2,
            "retrieve": 1 - (left[0] + right[0]) / 2,
            "to8": right[a],
            "to16": left[b],
        }
    return {"trial": trial, "error": error, "cosine": cos, "choices": choices}


def summary(songs):
    def rows(m):
        return {k: v["choices"][m] for k, v in songs.items()}

    keys = next(iter(songs.values()))["choices"].keys()
    base = rows("original")
    return {
        "n": len(songs),
        "cosine": float(np.mean([v["cosine"] for v in songs.values()])),
        "max_error": max(r["error"] for r in songs.values()),
        "means": {
            m: {k: float(np.mean([r[k] for r in rows(m).values()])) for k in FIELDS}
            for m in keys
        },
        "effects": {
            m: bootstrap_delta(base, rows(m), "requested")
            for m in keys
            if m != "original"
        },
        "vs_random": bootstrap_delta(rows("random"), rows("donor"), "requested"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument(
        "--exclude", type=Path, default=root / "score" / "part-cue.json"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arranger", action="store_true")
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--count", type=int, default=128)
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
    prior = read(args.exclude)["songs"]
    pool = examples(args.cache, args.overlap, codec, model.context, prior)
    if args.count_only:
        print("Eligible", sum(1 for _ in pool))
        return
    if not args.out or args.count < 2 or args.count % 2:
        parser.error("Use an output and equal splits")
    donors = {}
    songs = {}
    for sid, raw, trial in pool:
        x = torch.tensor(inputs(raw, trial, codec, args.arranger), dtype=torch.long)
        encoded = encode(model, x)
        if len(donors) < args.count // 2:
            donors[sid] = encoded[0]
            if len(donors) == args.count // 2:
                vectors, ids = direction(model, list(donors.values()))
        else:
            songs[sid] = measure(model, trial, encoded, vectors)
        del encoded
        n = len(songs) + len(donors)
        if n % 16 == 0:
            print(n, sid, flush=True)
        if n == args.count:
            break
    if len(songs) != args.count // 2:
        parser.error("Insufficient independent songs")
    artifact = args.out.with_suffix(".npz")
    artifact.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        artifact, **{k: v.numpy() for k, v in vectors.items()}, rank=ids.numpy()
    )
    result = {
        "version": VERSION,
        "weights": digest,
        "step": step,
        "arranger": args.arranger,
        "offsets": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "excluded": sha(args.exclude),
        "discovery": list(donors),
        "songs": songs,
        "summary": summary(songs),
    }
    write(args.out, result)
    print(result["summary"]["means"])


if __name__ == "__main__":
    main()
