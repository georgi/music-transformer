"""Why did a generated intro keep playing drums?

Replay the generated note positions up to the first pitched entry. At each
position measure the probability assigned to *all* non-drum programs. This
is conditional on the observed onset, before rejection of duplicate notes.
It is not the marginal probability that the sample would last this long.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.compare import read, write


def program_mass(model, h, positions, drum, temperature):
    source = model.project(h)
    pos = model.attribute(positions).expand_as(source)
    logits = model.heads[1](model.updates[0](source, pos))
    prob = (logits.float() / temperature).softmax(-1)
    return torch.cat((prob[..., :drum], prob[..., drum + 1 :]), dim=-1).sum(-1)


def muted_heads(model, embeddings, notes, positions, drum, temperature):
    """Remove a single head throughout the replay. Always include a sham row."""
    for i, layer in enumerate(model.backbone.layers):
        heads = layer.self_attn.config.num_attention_heads
        mask = torch.ones((heads + 1, 1, heads, 1))
        mask[1:, 0, :, 0] -= torch.eye(heads)

        def drop(_, args, mask=mask, heads=heads):
            x = args[0]
            return ((x.unflatten(-1, (heads, -1)) * mask).flatten(-2),)

        handle = layer.self_attn.o_proj.register_forward_pre_hook(drop)
        try:
            h = model.backbone(
                inputs_embeds=embeddings.expand(heads + 1, -1, -1), use_cache=False
            ).last_hidden_state[:, notes]
        finally:
            handle.remove()
        p = program_mass(model, h, positions, drum, temperature)
        yield i, p


@torch.inference_mode()
def measure(model, vocab, raw, temperature=0.95, limit=2048):
    drum = vocab["Program_-1"]
    drum_index = int(model.labels[2, drum])
    notes = raw[:, 0] == model.note
    entries = np.flatnonzero(notes & (raw[:, 2] != drum))
    end = min(len(raw), int(entries[0]) + 1 if len(entries) else len(raw), limit)
    x = torch.tensor(raw[:end], dtype=torch.long)
    notes = x[1:, 0] == model.note
    positions = x[1:, 1][notes]
    bars = (x[1:, 0] == model.bar).cumsum(0)[notes]
    times = (bars - 1).tolist()
    if not len(times):
        raise ValueError("No notes")
    base = model._embed(x[None, :-1])
    emb = model.form(base, x[None, :-1, 0]) if model.form else base

    def summary(p):
        per_bar = np.bincount(times, weights=p.numpy()).tolist()
        return {
            "mean": float(p.mean()),
            "per_bar": per_bar,
            "early": float(p[bars <= 8].mean()) if (bars <= 8).any() else None,
            "late": float(p[bars > 8].mean()) if (bars > 8).any() else None,
            "last": float(p[-1]),
        }

    def forward(data, temp):
        rep = model.backbone(inputs_embeds=data, use_cache=False).last_hidden_state
        return program_mass(model, rep[0, notes], positions, drum_index, temp)

    observed = forward(emb, temperature)
    modes = {
        "clean": summary(observed),
        "no_form": summary(forward(base, temperature)),
        "unit_temperature": summary(forward(emb, 1.0)),
    }
    for i, out in muted_heads(model, emb, notes, positions, drum_index, temperature):
        torch.testing.assert_close(out[0], observed, atol=1e-5, rtol=1e-4)
        for j in range(1, len(out)):
            modes[f"{i + 1}.{j}"] = summary(out[j])
    return {
        "count": len(times),
        "first_pitched": int(bars[-1]) if len(entries) and entries[0] < end else None,
        "bars": bars.tolist(),
        "p": observed.tolist(),
        "modes": modes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = read(args.sample.parent / "panel.json")
    policy = cfg["policy"]
    if (
        cfg["weights_sha256"] != sha(args.weights)
        or cfg.get("adjustment")
        or policy.get("ordered")
        or policy["top_p"] != 1
        or "focus" in cfg
    ):
        parser.error("Choose the original weights and an unmodified program sampler")
    model, vocab = checkpoint(args.weights)
    with np.load(args.sample, allow_pickle=False) as d:
        result = measure(model, vocab, d["rows"], policy["temperature"])
    result.update(weights=cfg["weights_sha256"], sample=sha(args.sample))
    write(args.out, result)
    print("Entry", result["first_pitched"], result["count"], "notes")
    ranked = sorted(
        ((k, v) for k, v in result["modes"].items() if "." in k),
        key=lambda item: item[1]["late"] or 0,
    )
    for k in [
        "clean",
        "unit_temperature",
        "no_form",
        *[row[0] for row in ranked[-5:]],
    ]:
        row = result["modes"][k]
        print(k, *(row[field] for field in ("early", "late", "last")))


if __name__ == "__main__":
    main()
