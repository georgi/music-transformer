"""Interchange one real attention-head activation across two aligned prefixes.

For each of 96 validation songs we append seven copies of the final note. The
first occurrence is the uncorrupted donor. At the eighth occurrence we replace
one head's output vector immediately before its output projection. All previous
keys and values are unchanged. The unmodified replay is the control in every
batch. Only validation is read.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.inspect_compound import describe_next, load_validation, meter_limits


def outcome(model, h, note, following, limit):
    target = following.expand(len(h), -1)
    scores = [model.event_head(h), *model._note_logits(h, target)]
    nll = sum(
        F.cross_entropy(y, model.labels[i, target[:, i]], reduction="none")
        for i, y in enumerate(scores)
    ) / math.log(2)
    raw = describe_next(model, h, note.expand(len(h), -1), limit.expand(len(h)), 1.0)
    return torch.stack([raw["same_row"], raw["stay"], raw["bar"], nll], dim=1)


@torch.inference_mode()
def patch(model, body, following, copies=8):
    if copies < 2 or body[-1, 0] != model.note:
        raise ValueError("Expected an intervention at a note")
    clean = len(body) - 1
    x = torch.cat([body, body[-1:].expand(copies - 1, -1)])
    emb = model._embed(x[None])
    if model.form:
        emb = model.form(emb, x[None, :, 0])
    limit = meter_limits(model, body)[-1]
    result = {}
    for i, layer in enumerate(model.backbone.layers):
        heads = layer.self_attn.config.num_attention_heads
        batch = heads + 1
        values = torch.arange(heads)

        def replace(module, args, batch=batch, values=values, heads=heads):
            # Batch entry zero is a true no-op. Each further entry is its
            # own intervention on one head, at the final query only.
            z = args[0].reshape(batch, len(x), heads, -1).clone()
            z[1 + values, -1, values] = z[0, clean, values]
            return (z.reshape_as(args[0]),)

        hook = layer.self_attn.o_proj.register_forward_pre_hook(replace)
        try:
            states = model.backbone(
                inputs_embeds=emb.expand(batch, -1, -1), use_cache=False
            ).last_hidden_state
        finally:
            hook.remove()
        h = torch.cat([states[:1, clean], states[:, -1]], dim=0)
        data = outcome(model, h, body[-1], following, limit)
        if i == 0:
            result["clean"] = data[0].tolist()
            result["corrupt"] = data[1].tolist()
        else:
            torch.testing.assert_close(
                data[:2],
                torch.tensor([result["clean"], result["corrupt"]]),
                atol=1e-4,
                rtol=1e-5,
            )
        for j, row in enumerate(data[2:].tolist()):
            result[f"{i + 1}.{j + 1}"] = row
    return result


def summarize(trials):
    keys = list(trials)
    a = keys[: len(keys) // 2]
    b = keys[len(keys) // 2 :]
    heads = [k for k in trials[keys[0]] if k not in ("clean", "corrupt")]

    def values(group, mode):
        return np.array([trials[k][mode] for k in group])

    selected = min(heads, key=lambda k: values(a, k)[:, 0].mean())
    summary = {}
    for label, group in [("selection", a), ("confirmation", b)]:
        summary[label] = {}
        baseline = values(group, "corrupt")
        rng = np.random.default_rng(108)
        idx = rng.integers(len(group), size=(3000, len(group)))
        for key in ["clean", "corrupt", *heads]:
            v = values(group, key)
            delta = v - baseline
            change = delta[idx].mean(1)
            summary[label][key] = {
                "mean": v.mean(0).tolist(),
                "delta": delta.mean(0).tolist(),
                "interval": np.quantile(change, [0.025, 0.975], axis=0).tolist(),
            }
    return selected, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/research/activation/patch.json")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--copies", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    config = {"weights": sha(args.weights), "copies": args.copies, "count": args.count}
    old = json.loads(args.out.read_text()) if args.out.exists() else {}
    if old.get("config", config) != config:
        raise ValueError("Configuration differs from the partial result")
    trials = old.get("trials", {})
    result = {
        "config": config,
        "fields": ["copy", "stay", "bar", "next_bits"],
        "trials": trials,
    }
    for key, x in load_validation(args.cache, vocab, args.count, 640):
        if key in trials:
            continue
        idx = (x[:, 0] == model.note).nonzero().flatten()
        if len(idx) < 16:
            continue
        n = int(idx[len(idx) // 2]) + 1
        t = patch(model, x[:n], x[n], args.copies)
        trials[key] = t
        if len(trials) % 4 == 0:
            print(
                len(trials),
                key,
                [round(t[k][0], 4) for k in ("clean", "corrupt", "1.1")],
                flush=True,
            )
            args.out.write_text(json.dumps(result, allow_nan=False))
    result["selected"], result["summary"] = summarize(trials)
    args.out.write_text(json.dumps(result, allow_nan=False))
    print("Selected", result["selected"], flush=True)
    for k in dict.fromkeys(["clean", "corrupt", "1.1", result["selected"]]):
        row = result["summary"]["confirmation"][k]
        print(
            k,
            np.round(row["mean"], 4),
            np.round(row["delta"], 4),
            np.round(np.array(row["interval"])[:, 0], 4),
        )


if __name__ == "__main__":
    main()
