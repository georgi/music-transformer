"""Controlled changes to the prefix and individual attention-head outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.inspect_compound import describe_next, load_validation, meter_limits


@torch.inference_mode()
def repeated_probe(model, body, counts=(1, 2, 4, 8, 16, 32, 64)):
    # Extra copies only extend the original prefix. A single causal pass gives
    # every counterfactual, up to float rounding.
    rows = torch.cat([body, body[-1:].expand(max(counts) - 1, -1)])
    idx = torch.as_tensor(counts) + len(body) - 2
    z = model._embed(rows[None])
    result = {}
    for mode in ("normal", "no_memory"):
        emb = model.form(z, rows[None, :, 0]) if mode == "normal" and model.form else z
        h = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state[0, idx]
        for top in (1.0, 0.95):
            probs = describe_next(
                model, h, rows[idx], meter_limits(model, rows)[idx], top
            )
            result[f"{mode}-{top}"] = {k: v.tolist() for k, v in probs.items()}
    return result


@torch.inference_mode()
def ablate(model, x, queries):
    # Mask one head's output in all positions of the causal replay. Parallel
    # batch elements are separate interventions. Include a no-op as row zero.
    inputs = x[None]
    embed = model._embed(inputs)
    if model.form:
        embed = model.form(embed, inputs[..., 0])
    rows = x[queries]
    limit = meter_limits(model, x)[queries]
    baseline = None
    ablations = []
    for i, layer in enumerate(model.backbone.layers):
        heads = layer.self_attn.config.num_attention_heads
        mask = torch.ones((heads + 1, 1, heads, 1))
        mask[1:, 0, :, 0] -= torch.eye(heads)

        def block(mod, args, mask=mask, heads=heads):
            h = args[0]
            return ((h.view(heads + 1, len(x), heads, -1) * mask).reshape_as(h),)

        hook = layer.self_attn.o_proj.register_forward_pre_hook(block)
        try:
            h = model.backbone(
                inputs_embeds=embed.expand(heads + 1, -1, -1), use_cache=False
            ).last_hidden_state[:, queries]
        finally:
            hook.remove()
        b, q, _ = h.size()
        out = describe_next(
            model, h.flatten(end_dim=1), rows.repeat(b, 1), limit.repeat(b), 1.0
        )
        probes = {
            key: value.reshape(b, q).mean(1).tolist() for key, value in out.items()
        }
        current = {k: v[0] for k, v in probes.items()}
        if baseline is None:
            baseline = current
        assert all(abs(current[k] - baseline[k]) < 1e-4 for k in current)
        for j in range(heads):
            ablations.append(
                {
                    "block": i + 1,
                    "head": j + 1,
                    **{k: v[j + 1] for k, v in probes.items()},
                }
            )
    return {"baseline": baseline, "ablations": ablations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument("--folder", type=Path, default=Path("data/research/activation"))
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--validation", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model, vocab = checkpoint(args.weights)
    trials = {}
    counts = [1, 2, 4, 8, 16, 32, 64]
    for key, x in load_validation(args.cache, vocab, args.validation, 640):
        indices = (x[:, 0] == model.note).nonzero().flatten()
        if len(indices) < 16:
            continue
        length = 1 + int(indices[len(indices) // 2])
        trials[key] = repeated_probe(model, x[:length], counts)
    for k in trials[next(iter(trials))]:
        for m in ["same_row", "stay"]:
            data = np.array([v[k][m] for v in trials.values()])
            print(
                k,
                m,
                len(data),
                data.mean(0).round(4),
                "deterministic",
                np.sum(data >= 0.999999, axis=0),
                flush=True,
            )
    (args.folder / "duplicates.json").write_text(
        json.dumps({"counts": counts, "trials": trials})
    )
    for name in ["frozen19", "frozen7", "loop19", "varied123"]:
        data = np.load(args.folder / f"{name}.npz")
        x = torch.tensor(data["rows"][:1200], dtype=torch.long)
        queries = (x[:, 0] == model.note).nonzero().flatten()[-100:]
        test = ablate(model, x, queries)
        (args.folder / f"ablate-{name}.json").write_text(json.dumps(test))
        top = sorted(test["ablations"], key=lambda t: t["same_row"])[:4]
        print(
            name,
            test["baseline"]["same_row"],
            [(t["block"], t["head"], round(t["same_row"], 4)) for t in top],
            flush=True,
        )


if __name__ == "__main__":
    main()
