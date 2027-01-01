"""Does restoring the fifth reply pitch help the next attack?

Marginalize exactly over the possible fifth pitches. The older player supplies
velocity and duration on attack five. The two restored values change only the
distribution of pitch five. Attack six uses the untouched edited cache.
"""

import argparse
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.answer_entry import align
from experiments.answer_heads import distributions
from experiments.answer_middle import replay
from experiments.colab import sha
from experiments.compare import read, write
from experiments.ensemble import predict
from experiments.metrics import bootstrap_delta
from experiments.stack_source import rebuild
from experiments.stack_trace import decision
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import Policy


def has_sixth(raw, source):
    """The source part continues with one unambiguous later pitch."""
    i = source + 1
    return (
        i < len(raw)
        and raw[i, sc.KIND] == sc.NOTE
        and raw[i, sc.A] > raw[source, sc.A]
        and (
            i + 1 == len(raw)
            or raw[i + 1, sc.KIND] != sc.NOTE
            or raw[i + 1, sc.A] != raw[i, sc.A]
        )
    )


def branches(model, layers, hidden, length):
    """Read one of many alternative tokens from the same cache per history.

    All candidates occupy the same position. Their attention includes that
    candidate itself and the whole prefix, never another candidate.
    """
    backbone = model.backbone
    pos = backbone.rotary_emb(hidden, torch.tensor([[length]], device=hidden.device))
    for block, kv in zip(backbone.layers, layers, strict=True):
        x = block.input_layernorm(hidden)
        attn = block.self_attn
        q, k, v = [
            f(x).view(*x.shape[:2], -1, attn.head_dim).transpose(1, 2)
            for f in (attn.q_proj, attn.k_proj, attn.v_proj)
        ]
        if q.shape != k.shape or q.shape != v.shape or kv.keys.size(2) != length:
            raise ValueError("Expected standard attention with a shared prefix")
        q, k = apply_rotary_pos_emb(q, k, *pos)
        prev = q @ kv.keys.transpose(-2, -1)
        own = (q * k).sum(-1, keepdim=True)
        p = (torch.cat([prev, own], dim=-1) * attn.scaling).softmax(-1)
        value = p[..., :-1] @ kv.values + p[..., -1:] * v
        hidden = hidden + attn.o_proj(value.transpose(1, 2).flatten(2))
        hidden = hidden + block.mlp(block.post_attention_layernorm(hidden))
    return backbone.norm(hidden)


def candidates(model, rows, layers, inputs, fifth):
    """Evaluate every pitch with the same timing and expression."""
    last = rows[:, -1]
    new = (last[:, sc.KIND] == sc.TRACK) & (last[:, sc.B] == sc.NEW)
    if not ((last[:, sc.KIND] == sc.NOTE) | new).all() or model.outline:
        raise ValueError("Need a written note or new part in the current bar")
    # A NOTE and a NEW header both carry only the completed-bar context.
    # It stays constant until the next BAR. Neither reads a pooled part.
    shared = inputs - model.embed(last)
    tokens = fifth.repeat(sc.PITCHES, 1)
    tokens[:, sc.B] = torch.arange(1, sc.PITCHES + 1, device=rows.device)
    hidden = model.embed(tokens)[None] + shared[:, None]
    return branches(model, layers, hidden, rows.size(1)), tokens


def probability(model, hidden, state, sixth):
    """P(next event is NOTE at the specified later onset and pitch)."""
    if not state.position < int(sixth[sc.A]) <= state.codec.limits[state.meter]:
        raise ValueError("The sixth attack needs to be later in this bar")
    history, n, _ = hidden.shape
    if n != sc.PITCHES or state.program == sc.DRUM:
        raise ValueError("Expected every legal pitched alternative")
    choices, kinds = [], []
    for pitch in range(1, n + 1):
        state.pitch = pitch
        choices.append(list(state.options_a(sc.NOTE)))
        kinds.append(state.kinds())
    h = hidden.flatten(0, 1)
    p = decision(
        model,
        h,
        choices * history,
        kinds * history,
        torch.arange(1, n + 1).repeat(history),
        sixth[sc.A].expand(len(h)),
        Policy(temperature=1.0),
    )
    # At a strictly later tick all pitched classes are legal again.
    pitch = predict(model, h, sixth)[:, int(sixth[sc.B]) - 1]
    return (p["p_same"] * pitch).reshape(history, n)


@torch.inference_mode()
def trace(model, codec, raw, source, target, delta, first, second):
    if (
        not has_sixth(raw, source)
        or raw[source, sc.A] != raw[target, sc.A]
        or model.a_start.device.type != "cpu"
        or model.reprise
        or model.profile
    ):
        raise ValueError("Use a matched fifth attack with a sixth source note")
    # Mask all three unknown fields of note five before constructing any input.
    prefix = raw[: target + 1].copy()
    prefix[-1, sc.B : sc.DURATION + 1] = raw[source, sc.B : sc.DURATION + 1]
    state = rebuild(codec, prefix[:-1], Policy())
    if (
        not state.writing
        or state.position >= prefix[-1, sc.A]
        or state.program != prefix[-1, sc.PROGRAM]
        or state.pitch_limit != sc.PITCHES
    ):
        raise ValueError("Not every fifth pitch is legal")
    if state.push(*prefix[-1, :5].tolist()) != prefix[-1].tolist():
        raise ValueError("Unreachable fifth event")
    x, rows, layers, inputs, dist, _, error = distributions(
        model, prefix, source, target, delta, first, second
    )
    hidden, _ = candidates(model, rows, layers, inputs, x[-1])
    next_given_pitch = probability(model, hidden, state, x[source + 1])
    index = int(x[source, sc.B]) - 1
    old = int(x[source + 1, sc.B])
    result = {
        "pitch": index + 1,
        "next_pitch": old,
        "next_position": int(x[source + 1, sc.A]),
        "max_error": error,
    }
    for label, p, q in (
        ("intact", dist[0], next_given_pitch[0]),
        ("edited", dist[1], next_given_pitch[1]),
        ("restored", dist[-1], next_given_pitch[1]),
    ):
        result[label] = {
            "fifth": float(p[index]),
            "sixth": float(p @ q),
            "both": float(p[index] * q[index]),
            "given_original": float(q[index]),
            "given_shift": float(q[index + delta]),
        }
    return result


def analyze(model, raw, item, trial, head, *, selection, codec):
    pairs = align(raw, item)
    if (
        pairs is None
        or pairs != [(p["source"], p["query"]) for p in trial["path"]]
        or item["digest"] != trial["digest"]
        or head != selection["first"]
    ):
        raise ValueError("Different query or first head")
    s, t = pairs[-1]
    if not has_sixth(raw, s):
        return None
    result = trace(model, codec, raw, s, t, trial["delta"], head, selection["second"])
    reference = selection["trials"][item["id"]]
    np.testing.assert_allclose(
        [result[k]["fifth"] for k in ("intact", "edited", "restored")],
        [
            reference["intact"],
            reference["edited"],
            reference["edited"] + reference["pair"],
        ],
        atol=2e-4,
        rtol=2e-4,
    )
    return result


def summarize(trials):
    fields = ("fifth", "sixth", "both", "given_original", "given_shift")
    branches = {
        k: {key: t[k] for key, t in trials.items() if t is not None}
        for k in ("intact", "edited", "restored")
    }
    summary = {
        name: {f: mean(d[f] for d in group.values()) for f in fields}
        for name, group in branches.items()
    }
    for k in ("intact", "restored"):
        summary[k + "_minus_edited"] = {
            f: bootstrap_delta(branches["edited"], branches[k], f) for f in fields[:3]
        }
    return summary


def run(root):
    path = root / "answer-heads.json"
    prior = read(path)
    if (
        sha(root / "answer-entry.json") != prior["prior"]
        or sha(root / "answer-head-selection.json") != prior["selection"]
        or sha(root / "best.pt") != prior["weights"]
    ):
        raise ValueError("The chosen heads or weights changed")
    codec = sc.ScoreCodec(tokenizer().vocab)
    _, _, trials = replay(root, partial(analyze, selection=prior, codec=codec))
    result = {
        "version": 1,
        "first": prior["first"],
        "second": prior["second"],
        "weights": prior["weights"],
        "prior": sha(path),
        "n": sum(x is not None for x in trials.values()),
        "total": len(trials),
        "trials": trials,
        "summary": summarize(trials),
    }
    write(root / "answer-follow.json", result)
    print(result["n"], "of", result["total"], "hand-offs")
    for k, values in result["summary"].items():
        print(k, values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root)
