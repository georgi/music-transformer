"""Find the heads carrying a pitch and distinguish routing from content.

Intervene at the *final* query only. Every earlier key/value stays fixed in
the altered context, so all single-block interventions reuse one KV cache.
The first half of the songs selects a head. The second half estimates the
effect of that single selection on held-back validation songs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.metrics import bootstrap_delta
from experiments.pitch_intervention import validation_trials

PATCHES = ("whole", "routing", "values", "note_value", "other_values")


def final_attention(layer, x, cache, pos):
    """Last-step multihead attention. Rows 2+ share the changed history."""
    a = layer.self_attn
    dim = a.head_dim
    n, width = x.shape
    h = layer.input_layernorm(x)
    q, k, v = (proj(h).view(n, -1, 1, dim) for proj in (a.q_proj, a.k_proj, a.v_proj))
    if k.shape != q.shape or width != q.shape[1] * dim:
        raise ValueError("This replay expects ordinary multi-head attention")
    q, k = apply_rotary_pos_emb(q, k, *pos)
    q, k, v = (y.squeeze(2) for y in (q, k, v))
    # Two actual trajectories, plus all interventions from previous layers.
    scores = (cache.keys[:, :, :, :] @ q[:2, :, :, None]).squeeze(-1)
    probs = (scores * a.scaling).softmax(-1)
    actual = (probs[:, :, None, :] @ cache.values).squeeze(2)
    if n == 2:
        return actual, probs
    prior_k, prior_v = cache.keys[1, :, :-1], cache.values[1, :, :-1]
    history = torch.bmm(q[2:].transpose(0, 1), prior_k.transpose(1, 2)).transpose(0, 1)
    current = (q[2:] * k[2:]).sum(-1, keepdim=True)
    p = (torch.cat([history, current], -1) * a.scaling).softmax(-1)
    extra = torch.bmm(p[..., :-1].transpose(0, 1), prior_v).transpose(0, 1)
    return torch.cat([actual, extra + p[..., -1:] * v[2:]]), probs


def head_alternatives(output, probs, values, index):
    # Swapping routing changes only the weights. Swapping content keeps the
    # altered probabilities, and substitutes either all values or one value.
    clean, edited = output[:2]
    restored_weights = (probs[0, :, None] @ values[1]).squeeze(1)
    restored_values = (probs[1, :, None] @ values[0]).squeeze(1)
    single = probs[1, :, index, None] * (values[0, :, index] - values[1, :, index])
    candidates = torch.stack(
        [
            clean,
            restored_weights,
            restored_values,
            edited + single,
            restored_values - single,
        ]
    )
    heads = len(clean)
    mask = torch.eye(heads, dtype=torch.bool, device=values.device)
    return torch.where(mask[None, :, :, None], candidates[:, None], edited).flatten(
        0, 1
    )


def pitch_logits(model, hidden, target):
    state = model.project(hidden)
    for i in range(2):
        token = target[i + 1].expand(len(hidden))
        state = model.updates[i](state, model.attribute(token))
    return model.heads[2](state)


@torch.inference_mode()
def trace(model, rows, example):
    t = example["query"]
    source, control = example["source"], example["control"]
    x = rows[:t][None].repeat(2, 1, 1)
    x[1, source, 3] = example["altered_pitch"]
    bb = model.backbone
    emb = model._embed(x)
    if model.form:
        emb = model.form(emb, x[..., 0])
    result = bb(inputs_embeds=emb, use_cache=True, output_hidden_states=True)
    pos = bb.rotary_emb(emb, torch.tensor([[t - 1]], device=x.device))
    h = emb[:, -1]
    names = ["clean", "edited"]
    attention = {}
    error = 0.0
    for i, layer in enumerate(bb.layers):
        actual = result.hidden_states[i][:, -1]
        error = max(error, float((h[:2] - actual).abs().max()))
        # Use the measured states for the unpatched trajectories.
        h = torch.cat([actual, h[2:]])
        cache = result.past_key_values.layers[i]
        output, p = final_attention(layer, h, cache, pos)
        alternatives = head_alternatives(output, p, cache.values, source)
        nheads = output.size(1)
        for j in range(nheads):
            attention[f"{i + 1}.{j + 1}"] = [
                float(p[0, j, source]),
                float(p[1, j, source]),
                float(p[0, j, control]),
                float(p[1, j, control]),
            ]
        names.extend(
            f"{i + 1}.{j + 1}:{part}" for part in PATCHES for j in range(nheads)
        )
        names.append(f"{i + 1}:mlp")
        attention_out = layer.self_attn.o_proj(
            torch.cat([output, alternatives]).flatten(1)
        )
        residual = torch.cat([h, h[1:2].expand(len(alternatives), -1)]) + attention_out
        mlp = layer.mlp(layer.post_attention_layernorm(residual))
        h = torch.cat([residual + mlp, residual[1:2] + mlp[:1]])
    hidden = bb.norm(h)
    error = max(
        error, float((hidden[:2] - result.last_hidden_state[:, -1]).abs().max())
    )
    if error > 0.001:
        raise RuntimeError(f"Final query replay drifted from the model ({error:.6g})")
    logits = pitch_logits(model, hidden, rows[t])
    a, b = (
        model.labels[3, example["original_pitch"]],
        model.labels[3, example["altered_pitch"]],
    )
    probs = logits.softmax(-1)
    output = torch.stack(
        [probs[:, a], probs[:, b], logits[:, a] - logits[:, b]], 1
    ).tolist()
    return {
        "trial": example,
        "error": error,
        "attention": attention,
        "outputs": dict(zip(names, output, strict=True)),
    }


def summarize(trials):
    ids = list(trials)
    a, b = ids[: len(ids) // 2], ids[len(ids) // 2 :]
    heads = list(trials[a[0]]["attention"])

    def mean(subset, name, j=0):
        return float(np.mean([trials[k]["outputs"][name][j] for k in subset]))

    def effects(subset):
        base = mean(subset, "edited")
        return {key: mean(subset, key + ":whole") - base for key in heads}

    discovery = effects(a)
    best = max(heads, key=discovery.get)

    def data(name):
        return {k: dict(enumerate(trials[k]["outputs"][name])) for k in b}

    comparison = {}
    for mode in ["clean", "edited", *[best + ":" + part for part in PATCHES]]:
        comparison[mode] = {
            "original": mean(b, mode),
            "shifted": mean(b, mode, 1),
            "log_odds": mean(b, mode, 2),
            "restore": bootstrap_delta(data("edited"), data(mode), 0),
        }
    return {
        "n": [len(a), len(b)],
        "selected": best,
        "discovery": discovery,
        "held_back": comparison,
        "selected_attention": np.mean(
            [trials[k]["attention"][best] for k in b], 0
        ).tolist(),
        "all_effects": effects(ids),
        "replay_max": max(x["error"] for x in trials.values()),
    }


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
        "--view", choices=("original", "unique", "ordered"), default="original"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("Use at least two songs")
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, vocab = checkpoint(args.weights)
    trials = {}
    for idx, rows, example in validation_trials(
        model, vocab, args.cache, args.overlap, args.view, args.limit
    ):
        trials[str(idx)] = trace(model, torch.tensor(rows, dtype=torch.long), example)
        if len(trials) % 8 == 0:
            print(len(trials), idx, flush=True)
        if len(trials) >= args.count:
            break
    if len(trials) != args.count:
        raise ValueError("Too few matching validation songs")
    result = summarize(trials)
    print(
        "Selected",
        result["selected"],
        "attention",
        result["selected_attention"],
        "max error",
        result["replay_max"],
    )
    for k, v in result["held_back"].items():
        print(k, round(v["original"], 4), round(v["shifted"], 4))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(
            {
                "sha256": digest,
                "view": args.view,
                "limit": args.limit,
                "summary": result,
                "entries": trials,
                "outputs": ["original", "shifted", "original_minus_shifted_logit"],
                "attention": [
                    "clean_source",
                    "edited_source",
                    "clean_control",
                    "edited_control",
                ],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
