"""Do the freeze-sensitive heads help on real music?

Measure the cost of disabling each head individually on uncorrupted validation
prefixes. The 'return' cohort predicts a pitched (position, program, pitch) key
already observed in a strictly earlier bar. Current-time duplicates are excluded.
The next target is used only to score outputs and label the cohorts.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.metrics import bootstrap_delta
from src.compound_codec import model_rows
from src.event_data import normalize

HEADS = [(7, 2), (1, 1), (7, 3)]


def cohorts(x, model):
    bars = (x[:, 0] == model.bar).cumsum(0)
    idx = torch.where((x[1:, 0] == model.note) & (x[1:, 2] != model.drum))[0]
    # The first eligible appearance is not necessarily the first row of a
    # chord. Record each key only once at a given onset.
    first, previous = {}, {}
    groups = {"return": [], "unseen": []}
    for i, t, key in zip(
        idx.tolist(), bars[idx + 1].tolist(), x[idx + 1, 1:4].tolist()
    ):
        k = tuple(key)
        if previous.get(k) == t:
            continue
        previous[k] = t
        if t >= 5:
            groups["return" if k in first else "unseen"].append(i)
        first.setdefault(k, t)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in groups.items() if v}, bars


def attention_overlap(layer, kwargs, indices, x, bars):
    """Attention to earlier notes sharing the next note's key, and a uniform control."""
    h = kwargs["hidden_states"]
    c, s = kwargs["position_embeddings"]
    q, k = [
        proj(h).view(len(h), h.size(1), -1, layer.head_dim)[0].transpose(0, 1)[None]
        for proj in (layer.q_proj, layer.k_proj)
    ]
    q, k = apply_rotary_pos_emb(q, k, c, s)
    scores = (q[0, :, indices] @ k[0].transpose(-1, -2)) * layer.scaling
    causal = torch.arange(len(x) - 1)[None, :] <= indices[:, None]
    weights = scores.masked_fill(~causal, -torch.inf).softmax(-1)
    earlier = bars[:-1][None, :] < bars[indices + 1, None]
    matching = (x[indices + 1, None, 1:4] == x[None, :-1, 1:4]).all(-1) & earlier
    return {
        "attention": (weights * matching).sum(-1).mean(-1).tolist(),
        "uniform": float(((matching & causal).sum(-1) / causal.sum(-1)).mean()),
    }


@torch.inference_mode()
def inspect(model, x, heads=HEADS, *, joint=False):
    groups, bars = cohorts(x, model)
    if not groups:
        return None
    target = x[1:]
    emb = model._embed(x[None, :-1])
    if model.form:
        emb = model.form(emb, x[None, :-1, 0])
    b = 1 + len(heads) + int(joint)
    result = {"cohorts": {}}
    hooks = []
    for layer in sorted({i for i, _ in heads}):
        attn = model.backbone.layers[layer - 1].self_attn
        dim = attn.head_dim
        mask = torch.ones(b, 1, dim * attn.config.num_attention_heads)
        for pos, (i, j) in enumerate(heads, 1):
            if i == layer:
                mask[pos, 0, (j - 1) * dim : j * dim] = 0
                if joint:
                    mask[-1, 0, (j - 1) * dim : j * dim] = 0

        def block(mod, args, mask=mask):
            return (args[0] * mask,)

        hooks.append(attn.o_proj.register_forward_pre_hook(block))
        if "return" in groups:
            loc = groups["return"]
            sel = loc[
                torch.linspace(0, len(loc) - 1, min(len(loc), 160)).round().long()
            ]

            def keep(mod, args, kwargs, layer=layer, sel=sel):
                result[f"layer-{layer}"] = attention_overlap(mod, kwargs, sel, x, bars)

            hooks.append(attn.register_forward_pre_hook(keep, with_kwargs=True))
    try:
        h = model.backbone(
            inputs_embeds=emb.expand(b, -1, -1), use_cache=False
        ).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    truth = target[None].expand(b, -1, -1)
    losses = []
    for i, y in enumerate([model.event_head(h), *model._note_logits(h, truth)]):
        losses.append(
            F.cross_entropy(
                y.flatten(0, 1),
                model.labels[i, truth[..., i]].flatten(),
                reduction="none",
            ).reshape(b, -1)
            / math.log(2)
        )
    loss = torch.stack(losses, dim=-1)
    labels = ["clean", *[f"{i}.{j}" for i, j in heads]]
    if joint:
        labels.append("joint")
    for key, idx in groups.items():
        means = loss[:, idx].mean(1)
        result["cohorts"][key] = {
            "n": len(idx),
            **{
                label: {"fields": row.tolist(), "total": float(row.sum())}
                for label, row in zip(labels, means)
            },
        }
    return result


def summarize(records, heads=HEADS, *, joint=False):
    result = {}
    for cohort in ["return", "unseen"]:
        trials = {
            k: d["cohorts"][cohort]
            for k, d in records.items()
            if cohort in d["cohorts"]
        }
        base = {k: d["clean"] for k, d in trials.items()}
        row = {
            "songs": len(trials),
            "notes": sum(t["n"] for t in trials.values()),
            "baseline": float(np.mean([d["total"] for d in base.values()])),
        }
        for key in [f"{i}.{j}" for i, j in heads] + (["joint"] if joint else []):
            altered = {k: d[key] for k, d in trials.items()}
            row[key] = bootstrap_delta(base, altered, "total")
            diff = [
                np.array(d[key]["fields"]) - d["clean"]["fields"]
                for d in trials.values()
            ]
            row[key]["fields"] = np.mean(diff, 0).tolist()
        if cohort == "return":
            for i, j in heads:
                key = f"{i}.{j}"
                row[key]["attention"] = float(
                    np.mean(
                        [records[k][f"layer-{i}"]["attention"][j - 1] for k in trials]
                    )
                )
                row["uniform"] = float(
                    np.mean([records[k][f"layer-{i}"]["uniform"] for k in trials])
                )
        result[cohort] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/research/activation/recall.json")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument(
        "--view", default="original", choices=["original", "unique", "ordered"]
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument(
        "--heads", nargs="+", help="Layer.head, one-based, e.g. 7.2 7.4"
    )
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    heads = (
        HEADS if not args.heads else [tuple(map(int, t.split("."))) for t in args.heads]
    )
    if len(set(heads)) != len(heads) or not all(
        len(t) == 2
        and 1 <= t[0] <= len(model.backbone.layers)
        and 1 <= t[1] <= model.backbone.config.num_attention_heads
        for t in heads
    ):
        parser.error("Choose distinct, available heads")
    with np.load(args.cache, allow_pickle=False) as d:
        assert json.loads(str(d["vocab"])) == vocab
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    # Disjoint from the activation patching sample.
    reserved = set(np.random.default_rng(20261214).permutation(len(songs))[:96])
    for path in args.exclude:
        blocked = json.loads(path.read_text())
        if "8" in blocked:
            ids = [k for k, v in blocked["8"]["records"].items() if v["matches"]]
        else:
            ids = blocked.get("records", blocked.get("entries"))
        if ids is None:
            parser.error(f"No song identifiers in {path}")
        reserved.update(map(int, ids))
    results = {}
    for idx in np.random.default_rng(9125).permutation(len(songs)):
        if idx in reserved:
            continue
        song = songs[idx]
        rows = normalize(song[model_rows(song, vocab)], vocab, args.view)
        body = rows[: args.limit - 1]
        x = torch.tensor(
            np.vstack(([model.bos] + [model.pad] * 5, body)), dtype=torch.long
        )
        trial = inspect(model, x, heads, joint=args.joint)
        if trial:
            results[str(idx)] = trial
        if len(results) % 8 == 0:
            print(len(results), flush=True)
        if len(results) >= args.count:
            break
    if len(results) != args.count:
        raise ValueError("Insufficient songs")
    stats = summarize(results, heads, joint=args.joint)
    for k, m in stats.items():
        print(k, m["songs"], m["notes"], "clean", round(m["baseline"], 3))
        for key in [f"{i}.{j}" for i, j in heads] + (["joint"] if args.joint else []):
            print(
                key,
                [round(m[key][q], 4) for q in ("mean_change", "low", "high")],
                np.round(m[key]["fields"], 3),
                round(m[key].get("attention", 0), 4),
            )
    args.out.write_text(
        json.dumps(
            {"summary": stats, "records": results, "sha256": sha(args.weights)},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
