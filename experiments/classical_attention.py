"""Reconstruct selected attention rows and verify them against the live decoder.

The bar-start query sees the meter, before the next instrument or note.
Scores are descriptive. Use the paired cache intervention to test dependence.
"""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import load, songs
from experiments.classical_motif_probe import interval
from experiments.score_history import excerpt
from src import score_codec as sc


@torch.inference_mode()
def trace(model, raw, start):
    """Keep only queries at the selected meters and the corresponding head outputs."""
    if model.training or model.rotary != "token":
        raise ValueError("Use a token-rotary evaluation player")
    x = torch.as_tensor(raw, dtype=torch.long, device=model.a_start.device)
    bars = (x[:, sc.KIND] == sc.BAR).nonzero().flatten()
    at = bars[bars >= start]
    if not len(at) or int(at[0]) != start or not (bars < start).sum() > 16:
        raise ValueError("Begin at a meter with more than 16 previous bars")
    layers = model.backbone.layers
    queries, heads, rotary = [], [], []

    def query_hook(module, args, output):
        queries.append(output[0, at])

    def heads_hook(module, args):
        heads.append(args[0][0, at])

    def position_hook(module, args, output):
        rotary.extend(part[0, at] for part in output)

    with ExitStack() as stack:
        register = stack.enter_context
        register(model.backbone.rotary_emb.register_forward_hook(position_hook))
        for layer in layers:
            attn = layer.self_attn
            query = getattr(attn, "q_norm", attn.q_proj)
            register(query.register_forward_hook(query_hook))
            register(attn.o_proj.register_forward_pre_hook(heads_hook))
        out = model.decode_embeddings(model.contextualize(x[None]), x[None], cache=True)
    cos, sin = (v[None] for v in rotary)
    index = torch.arange(len(x), device=x.device)
    allowed = index[None] <= at[:, None]
    # Keep the cut fixed at the history probe's 16-bar boundary.
    cut = bars[bars < start][-16]
    regions = {
        "header": index < bars[0],
        "distant": (index >= bars[0]) & (index < cut),
        "recent": (index >= cut) & (index[None] < at[:, None]),
        "self": index[None] == at[:, None],
    }
    data = []
    errors = []
    for layer, query, observed, cache in zip(
        layers, queries, heads, out.past_key_values.layers, strict=True
    ):
        attn = layer.self_attn
        q = query.reshape(len(at), -1, attn.head_dim).transpose(0, 1)
        first, second = q.chunk(2, dim=-1)
        q = q * cos + torch.cat((-second, first), dim=-1) * sin
        groups = attn.num_key_value_groups
        k = cache.keys[0].repeat_interleave(groups, dim=0)
        v = cache.values[0].repeat_interleave(groups, dim=0)
        logits = q @ k.transpose(-2, -1) * attn.scaling
        p = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
        reconstructed = (p @ v).transpose(0, 1).reshape_as(observed)
        errors.append(float((reconstructed - observed).abs().max()))
        torch.testing.assert_close(reconstructed, observed, rtol=2e-4, atol=2e-4)
        metrics = {k: (p * mask).sum(-1) for k, mask in regions.items()}
        torch.testing.assert_close(
            sum(metrics.values()), torch.ones_like(metrics["self"])
        )
        metrics["peak"] = p.amax(-1)
        metrics["entropy_bits"] = -(p * p.clamp_min(1e-30).log2()).sum(-1)
        metrics["query_rms"] = q.square().mean(-1).sqrt()
        metrics["logit_sd"] = torch.stack(
            [logits[:, i, : pos + 1].std(-1) for i, pos in enumerate(at)], dim=1
        )
        data.append({k: v.mean(-1).tolist() for k, v in metrics.items()})
    return {
        "rows_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "meters": len(at),
        "max_error": max(errors),
        "layers": data,
    }


def summarize(pieces):
    rows = list(pieces.values())
    groups = [p["group"] for p in rows]
    result = {
        "passages": len(rows),
        "works": len(set(groups)),
        "queries": sum(p["meters"] for p in rows),
        "max_error": max(p["max_error"] for p in rows),
        "means": {},
        "by_layer": {},
    }
    for metric in rows[0]["layers"][0]:
        values = np.asarray([[layer[metric] for layer in p["layers"]] for p in rows])
        result["means"][metric] = interval(values.mean((1, 2)), groups)
        result["by_layer"][metric] = values.mean((0, 2)).tolist()
    return result


def paired_attention(baseline, candidate, history):
    """Compare mean attention per movement, with a work-level paired bootstrap."""
    if (
        not baseline
        or baseline.keys() != candidate.keys()
        or baseline.keys() != history.keys()
    ):
        raise ValueError("Attention and memory probes require the same passages")
    groups, change = [], []
    for k, left in baseline.items():
        right = candidate[k]
        for field in ("group", "rows_sha256"):
            if left[field] != right[field] or left[field] != history[k][field]:
                raise ValueError("Attention and memory passages differ")
        if left["meters"] != right["meters"]:
            raise ValueError("Different query locations")
        groups.append(left["group"])
        change.append(
            {
                name: np.mean([layer[name] for layer in right["layers"]])
                - np.mean([layer[name] for layer in left["layers"]])
                for name in left["layers"][0]
            }
        )
    return {
        metric: interval([item[metric] for item in change], groups)
        for metric in change[0]
    }


def evaluate(path):
    model, c, meta = load(path, TARGET)
    pieces = {}
    for row, packed in songs(TARGET, c, "validation"):
        window = next(c.windows(packed, model.context))
        target = excerpt(window, start=65, length=4, minimum=24)
        if target is not None:
            item = trace(model, *target)
            item["group"] = row["group"]
            pieces[row["digest"]] = item
            if len(pieces) % 10 == 0:
                print("Verified", len(pieces), flush=True)
    return {**meta, "summary": summarize(pieces), "pieces": pieces}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    result = evaluate(args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(result["summary"]["means"])
