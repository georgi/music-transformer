"""Where does an earlier player's pitch enter the last prediction?

At the fifth attack, mix the two complete KV histories in 16 ways. Include
the input embedding at the final position in the remaining-context channel.
Always recompute the current token's Q, K and V from the intervened state.
"""

import argparse
from itertools import permutations
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.answer_entry import align
from experiments.answer_middle import replay
from experiments.colab import sha
from experiments.compare import write
from experiments.countdown import hidden_pair
from experiments.ensemble import predict
from experiments.metrics import bootstrap_delta
from src import score_codec as sc

CHANNELS = ("head_value", "other_values", "source_keys", "elsewhere")
MASKS = range(16)


def shares(probs):
    """Average marginal recovery across all 24 restoration orders."""
    if len(probs) != 16 or not np.isfinite(probs).all():
        raise ValueError("Need every restoration subset")
    changes = {key: [] for key in CHANNELS}
    for order in permutations(range(4)):
        mask = 0
        for i in order:
            new = mask | 1 << i
            changes[CHANNELS[i]].append(probs[new] - probs[mask])
            mask = new
    result = {k: float(mean(v)) for k, v in changes.items()}
    np.testing.assert_allclose(sum(result.values()), probs[15] - probs[0], atol=1e-6)
    return result


def attention(layer, hidden, kv, pos, source, selected):
    """Group masks by the background cache so no prefix is expanded 16 times."""
    a = layer.self_attn
    h = layer.input_layernorm(hidden)
    q, k, v = [
        proj(h).view(16, -1, 1, a.head_dim) for proj in (a.q_proj, a.k_proj, a.v_proj)
    ]
    if k.shape != q.shape or v.shape != q.shape or h.size(-1) != q.size(1) * a.head_dim:
        raise ValueError("Expected ordinary multi-head attention")
    q, k = apply_rotary_pos_emb(q, k, *pos)
    q, k, v = (t.squeeze(2) for t in (q, k, v))
    # Mask 0 uses the edited background (row 1). Mask 8 restores row 0.
    # Recompute the source logit with either key, using each current query.
    logits = torch.cat(
        [
            torch.bmm(g.transpose(0, 1), kv.keys[i, :, :-1].transpose(1, 2)).transpose(
                0, 1
            )
            for i, g in ((1, q[:8]), (0, q[8:]))
        ]
    )
    code = torch.arange(16, device=q.device)
    key = kv.keys[:, :, source][(code & 4 == 0).long()]
    logits[:, :, source] = (q * key).sum(-1)
    self_score = (q * k).sum(-1, keepdim=True)
    p = (torch.cat([logits, self_score], dim=-1) * a.scaling).softmax(-1)
    source_p = p[:, :, source, None].clone()
    p[:, :, source] = 0
    rest = torch.cat(
        [
            torch.bmm(g[:, :, :-1].transpose(0, 1), kv.values[i, :, :-1]).transpose(
                0, 1
            )
            for i, g in ((1, p[:8]), (0, p[8:]))
        ]
    )
    value = kv.values[:, :, source][(code & 2 == 0).long()]
    if selected is not None:
        if not 0 <= selected < q.size(1):
            raise ValueError("Unknown attention head")
        value[:, selected] = kv.values[:, selected, source][(code & 1 == 0).long()]
    return rest + source_p * value + p[:, :, -1:] * v


@torch.inference_mode()
def trace(model, rows, selected, source):
    layer, head = [int(x) - 1 for x in selected.split(".")]
    if (
        model.training
        or model.rotary != "token"
        or len(rows) != 2
        or not 0 <= source < rows.shape[1] - 1
        or not 0 <= layer < len(model.backbone.layers)
    ):
        raise ValueError("Use two histories and a valid earlier pitch")
    real, pos, states = hidden_pair(model, rows)
    hidden = states[0].flip(0).repeat_interleave(8, dim=0)
    for i, block in enumerate(model.backbone.layers):
        outputs = attention(
            block,
            hidden,
            real.past_key_values.layers[i],
            pos,
            source,
            head if i == layer else None,
        )
        r = hidden + block.self_attn.o_proj(outputs.flatten(1))
        hidden = r + block.mlp(block.post_attention_layernorm(r))
    hidden = model.backbone.norm(hidden)
    target = real.last_hidden_state[:, -1]
    restored = hidden[[15, 0]]
    torch.testing.assert_close(restored, target, atol=2e-4, rtol=2e-4)
    return hidden, float((restored - target).abs().max())


@torch.inference_mode()
def analyze(model, raw, item, trial, head):
    pairs = align(raw, item)
    if (
        pairs is None
        or trial["digest"] != item["digest"]
        or pairs != [(r["source"], r["query"]) for r in trial["path"]]
        or trial["delta"] not in (-1, 1)
    ):
        raise ValueError("Changed source or query")
    s, t = pairs[-1]
    x = torch.as_tensor(raw, dtype=torch.long, device=model.a_start.device)
    rows = x[:t].repeat(2, 1, 1)
    rows[1, s, sc.B] += trial["delta"]
    hidden, error = trace(model, rows, head, s)
    probs = predict(model, hidden, x[t])[:, int(x[s, sc.B]) - 1].tolist()
    old = trial["path"][-1]
    # This independent single-value intervention must reproduce the prior
    # experiment, in addition to reproducing both natural predictions.
    np.testing.assert_allclose(
        [probs[0], probs[15], probs[1] - probs[0]],
        [old["edited"], old["original"], old["gain"]],
        atol=2e-4,
        rtol=2e-4,
    )
    return {
        "source": s,
        "query": t,
        "max_error": error,
        "probs": probs,
        "shares": shares(probs),
        "total": probs[-1] - probs[0],
        "head_only": probs[1] - probs[0],
        "other_values_only": probs[2] - probs[0],
        "all_values_only": probs[3] - probs[0],
        "source_only": probs[7] - probs[0],
        "context_only": probs[8] - probs[0],
        "source_with_context": probs[15] - probs[8],
    }


def summarize(trials):
    values = {k: {**v, **v["shares"]} for k, v in trials.items()}
    fields = (
        *CHANNELS,
        "total",
        "head_only",
        "other_values_only",
        "all_values_only",
        "source_only",
        "context_only",
        "source_with_context",
    )
    baseline = {k: dict.fromkeys(fields, 0) for k in trials}
    return {f: bootstrap_delta(baseline, values, f) for f in fields}


def run(root):
    parent, prior, trials = replay(root, analyze)
    result = {
        "version": 1,
        "weights": prior["weights"],
        "prior": sha(parent),
        "head": prior["head"],
        "step": prior["step"],
        "channels": CHANNELS,
        "max_error": max(t["max_error"] for t in trials.values()),
        "summary": summarize(trials),
        "trials": trials,
    }
    if result["max_error"] > 2e-4:
        raise ValueError("Inaccurate replay")
    write(root / "answer-paths.json", result)
    for field in CHANNELS:
        print(field, result["summary"][field], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    run(p.parse_args().root)
