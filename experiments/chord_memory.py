"""Replay a guitar vamp with the third lowered by a semitone.

Each pitch query is evaluated independently in its own causal past. Patches
change only a single head at that query. The two full passes cache the
unmodified and minor versions of every past key and value.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.colab import sha
from experiments.compare import read, write
from experiments.score_panel import checkpoint, verify, verify_sample
from src import score_codec as sc

VERSION = 1


def vamp(raw, codec, pg=26, start=61, stop=69):
    """Intervene on one guitar only. Keep the ensemble and other chord tones."""
    i = int(codec.pitch[codec.vocab["Pitch_59"]])
    assert codec.pitch[codec.vocab["Pitch_58"]] == i - 1
    player = (
        (raw[:, sc.KIND] == sc.NOTE)
        & (raw[:, sc.PROGRAM] == pg + 2)
        & (raw[:, sc.MEASURE] >= start)
        & (raw[:, sc.MEASURE] < stop)
    )
    at = np.flatnonzero(player & (raw[:, sc.B] == i))
    if not len(at) or (raw[at - 1, sc.A] != raw[at, sc.A]).any():
        raise ValueError("Expected the third of a guitar chord")
    minor, soft = raw.copy(), raw.copy()
    minor[at, sc.B] -= 1
    soft[player, sc.VELOCITY] = np.maximum(1, soft[player, sc.VELOCITY] - 2)
    for data in (raw, minor, soft):
        verify(data[: at[-1] + 1], codec)
    return at, np.stack((raw, minor, soft))[:, : at[-1] + 1]


def qkv(layer, states, pos):
    attn = layer.self_attn
    h = layer.input_layernorm(states)
    shape = (*h.shape[:2], -1, attn.head_dim)
    q, k, v = (
        proj(h).reshape(shape).transpose(1, 2)
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
    )
    if q.shape != k.shape:
        raise ValueError("Need standard multi-head attention")
    q, k = apply_rotary_pos_emb(q, k, *pos)
    return q, k, v


def probabilities(model, h, labels):
    """Unmasked pitch forecast conditional on the event type and onset."""
    state = model.project(h)
    for i, ids in enumerate(model._ids(labels)[:2]):
        state, logits = model.attribute_step(state, i, ids.expand(h.shape[:2]))
    return logits[..., : sc.PITCHES].float().softmax(-1)


class ParallelQueries:
    """Use a triangular mask even when all of the queries share one cache."""

    def __init__(self, model, pair, at):
        if (
            model.training
            or model.rotary != "token"
            or model.vertical
            or model.echo
            or model.onsets
            or len(pair) != 2
            or not len(at)
            or min(at) < 1
            or max(at) >= pair.shape[1]
            or not (np.diff(at) > 0).all()
        ):
            raise ValueError("Supply two ordinary Score histories and sorted targets")
        self.net = model
        self.layers = model.backbone.layers
        self.at = torch.as_tensor(at, dtype=torch.long, device=pair.device)
        self.query = self.at - 1
        self.labels = pair[0, self.at]
        self.row = torch.arange(pair.shape[1] - 1, device=pair.device)
        self.sources = torch.isin(self.row, self.at)
        self.past = self.row[None] < self.query[:, None]
        x = pair[:, :-1]
        self.states = []
        inputs = model.contextualize(x)
        self.pos = model.backbone.rotary_emb(inputs, self.query[None])

        def capture(_, args):
            self.states.append(args[0][:, self.query])

        hooks = [layer.register_forward_pre_hook(capture) for layer in self.layers]
        try:
            output = model.decode_embeddings(inputs, x, cache=True)
        finally:
            for hook in hooks:
                hook.remove()
        self.cache = output.past_key_values.layers
        self.full = output.last_hidden_state[:, self.query]
        self.probs = probabilities(model, self.full, self.labels)

    def attention(self, i):
        """Recover both actual attention paths, including the query itself."""
        layer = self.layers[i]
        q = qkv(layer, self.states[i], self.pos)[0]
        scores = q @ self.cache[i].keys.transpose(-1, -2) * layer.self_attn.scaling
        scores.masked_fill_(self.row[None] > self.query[:, None], -torch.inf)
        p = scores.softmax(-1)
        return p @ self.cache[i].values, p, scores

    def finish(self, i, heads):
        """Run subsequent layers with pre-query cache and fresh self K/V."""
        h = self.states[i][1]
        for j in range(i, len(self.layers)):
            layer = self.layers[j]
            if j != i:
                q, k, v = qkv(layer, h, self.pos)
                keys, values = self.cache[j].keys[1], self.cache[j].values[1]
                scores = q @ keys.transpose(-1, -2)
                scores.masked_fill_(~self.past, -torch.inf)
                current = (q * k).sum(-1, keepdim=True)
                p = (
                    torch.cat((scores, current), -1) * layer.self_attn.scaling
                ).softmax(-1)
                heads = (p[..., :-1] @ values) + p[..., -1:] * v
            h = h + layer.self_attn.o_proj(heads.transpose(1, 2).flatten(2))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        final = self.net.backbone.norm(h)
        torch.testing.assert_close(final[0], self.full[1], atol=2e-4, rtol=2e-4)
        return probabilities(self.net, final, self.labels), float(
            (final[0] - self.full[1]).abs().max()
        )

    def search(self, i):
        out, p, _ = self.attention(i)
        original, edited = self.cache[i].values
        change = (p[1] * (self.sources & self.past)) @ (original - edited)
        n = len(change)
        heads = out[1].expand(n + 1, -1, -1, -1).clone()
        idx = torch.arange(n, device=heads.device)
        heads[idx + 1, idx] += change
        return self.finish(i, heads)

    def restore(self, i, j):
        """Identify which earlier positions and which projection carry the effect."""
        out, p, scores = self.attention(i)
        p = p[1, j]
        before, after = self.cache[i].values[:, j]
        clean_key, edited_key = self.cache[i].keys[:, j]
        delta = before - after
        eligible = self.sources & self.past
        last = self.row == self.row.masked_fill(~eligible, -1).amax(1, keepdim=True)
        neighbor = torch.isin(self.row, self.query)
        control = neighbor & (self.row[None] + 1 < self.query[:, None])
        q = qkv(self.layers[i], self.states[i][1:2], self.pos)[0][0, j]
        from_clean = q @ (clean_key - edited_key).T * self.layers[i].self_attn.scaling
        new_p = (scores[1, j] + from_clean * eligible).softmax(-1)
        patches = {
            "unchanged": torch.zeros_like(out[1, j]),
            "values": (p * eligible) @ delta,
            "last": (p * last) @ delta,
            "older": (p * (eligible & ~last)) @ delta,
            "neighbor": (p * control) @ delta,
            "keys": (new_p - p) @ after,
            "whole": out[0, j] - out[1, j],
        }
        heads = out[1].expand(len(patches), -1, -1, -1).clone()
        heads[:, j] += torch.stack(list(patches.values()))
        forecasts, error = self.finish(i, heads)
        return (
            dict(zip(patches, forecasts, strict=True)),
            {"sources": (p * eligible).sum(-1), "last": (p * last).sum(-1)},
            error,
        )


@torch.inference_mode()
def trial(model, raw, codec, split=65):
    at, examples = vamp(raw, codec)
    x = torch.tensor(examples, dtype=torch.long, device=model.a_start.device)
    a = ParallelQueries(model, x[:2], at)
    b = int(a.labels[0, sc.B]) - 1
    early = a.labels[:, sc.MEASURE] < split
    if not early.any() or early.all():
        raise ValueError("Need both discovery and later queries")
    gains = {}
    errors = []
    for i in range(len(a.layers)):
        prob, err = a.search(i)
        errors.append(err)
        for j, p in enumerate(prob[1:]):
            gains[i, j] = float((p[early, b] - prob[0, early, b]).mean())
    i, j = max(gains, key=gains.get)
    paths, attention, err = a.restore(i, j)
    errors.append(err)
    soft = model.hidden(x[2:, :-1])[:, a.query]
    paths.update(
        major=a.probs[0],
        minor=a.probs[1],
        softer=probabilities(model, soft, a.labels)[0],
    )
    result = {
        "head": f"{i + 1}.{j + 1}",
        "discovery": {f"{l + 1}.{h + 1}": v for (l, h), v in gains.items()},
        "split": split,
        "max_error": max(errors),
        "queries": at.tolist(),
        "bar": a.labels[:, sc.MEASURE].tolist(),
        "tick": (a.labels[:, sc.A] - 1).tolist(),
        "attention": {k: v.tolist() for k, v in attention.items()},
        "forecasts": {
            k: {"B": v[:, b].tolist(), "Bb": v[:, b - 1].tolist()}
            for k, v in paths.items()
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--panel", type=Path, default=root / "augmented" / "listening")
    parser.add_argument("--arms", nargs="+", default=["augmented", "score", "scale"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = args.panel / "sample-7"
    verify_sample(path, 7)
    source = path.with_suffix(".score.npz")
    with np.load(source, allow_pickle=False) as d:
        raw = d["score"]
    for name in args.arms:
        folder = args.panel.parent.parent / name
        weights = folder / "best.pt"
        if (
            name == "augmented"
            and sha(weights) != read(args.panel / "panel.json")["weights_sha256"]
        ):
            raise ValueError("Sample and model differ")
        model, codec, _, step = checkpoint(weights)
        result = trial(model, raw, codec)
        write(
            folder / "chord-memory.json",
            dict(
                result,
                version=VERSION,
                step=step,
                sample=sha(source),
                weights=sha(weights),
            ),
        )
        print(name, result["head"], result["max_error"], flush=True)
        del model


if __name__ == "__main__":
    main()
