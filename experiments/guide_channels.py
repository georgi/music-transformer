"""Which feed-forward channels carry the planned destination?

Replay the final query with its original or redirected instruction. At a
chosen layer record the gated activations immediately before down_proj.
Rank channels on one group of songs by the average signed integral of their
contributions to the original-vs-alternative probability difference. On
unseen songs actually swap selected activations and their complements.
Check those interventions against random groups and a magnitude-only rule.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.colab import sha
from experiments.compare import write
from experiments.countdown import hidden_pair
from experiments.guide_intervention import candidates
from experiments.guide_trace import readout
from experiments.metrics import bootstrap_delta
from experiments.part_intervention import examples
from experiments.pitch_trace import final_attention
from experiments.score_panel import checkpoint
from src import score_codec as sc


class Query:
    """Cache two histories. All mixed queries use the edited keys and values."""

    @torch.no_grad()
    def __init__(self, model, raw, trial, layer):
        if not model.outline or model.training:
            raise ValueError("Choose an evaluated outline model")
        self.trial = trial
        self.model = model
        layers = model.backbone.layers
        if not 1 <= layer <= len(layers):
            raise ValueError("Choose an existing layer, numbered from one")
        self.layer = layer
        block = layers[layer - 1]
        q, j = trial["query"], trial["guide"]
        both = torch.tensor(raw[: q + 1], dtype=torch.long).repeat(2, 1, 1)
        both[1, j, sc.A] = sc.NEW + trial["other"]
        self.target = both[:, 1:]
        values, outputs = [], []

        def capture_inputs(m, x):
            values.append(x[0][:, -1].clone())

        def capture_outputs(m, x, y):
            hidden = y[0] if isinstance(y, tuple) else y
            outputs.append(hidden[:, -1].clone())

        handles = [
            block.mlp.down_proj.register_forward_pre_hook(capture_inputs),
            block.register_forward_hook(capture_outputs),
        ]
        try:
            self.result, self.positions, _ = hidden_pair(model, both[:, :-1])
        finally:
            for handle in handles:
                handle.remove()
        (z,), (self.output,) = values, outputs
        self.change = z[0] - z[1]
        self.weight = block.mlp.down_proj.weight.detach()
        self.magnitude = self.change.abs() * self.weight.norm(dim=0)
        self.bank = [self.result.last_hidden_state] if model.pointer else []

    def replay(self, fractions):
        """One vector of mixing weights per intervention, shared history."""
        if fractions.ndim != 2 or fractions.size(1) != self.change.numel():
            raise ValueError("Need one mixing weight per channel")
        layers = self.model.backbone.layers
        h = self.output[1] + F.linear(fractions * self.change, self.weight)
        h = torch.cat((self.output, h))
        for i in range(self.layer, len(layers)):
            block = layers[i]
            cache = self.result.past_key_values.layers[i]
            output, _ = final_attention(block, h, cache, self.positions)
            h = h + block.self_attn.o_proj(output.flatten(1))
            h = h + block.mlp(block.post_attention_layernorm(h))
        h = self.model.backbone.norm(h)
        # guide_trace reserves the last row for the unedited direct readout.
        if self.model.binding:
            h = torch.cat((h, h[1:2]))
        return readout(self.model, h, self.target, self.bank, self.trial)[
            : 2 + len(fractions)
        ]

    @torch.enable_grad()
    def rank(self, points=16):
        """Gauss–Legendre quadrature along the edited-to-clean activation path."""
        if points < 2:
            raise ValueError("Expected at least two quadrature points")
        u, w = np.polynomial.legendre.leggauss(points)
        t = self.change.new_tensor((u + 1) / 2)
        f = torch.cat([t.new_tensor([0, 1]), t])[:, None].repeat(1, len(self.change))
        f.requires_grad_()
        values = self.replay(f)[2:]
        (gradient,) = torch.autograd.grad(values[2:].sum(), f)
        integral = self.change.new_tensor(w / 2) @ gradient[2:]
        error = float((integral.sum() - values[1] + values[0]).detach().abs())
        return integral, error

    @torch.no_grad()
    def check(self, masks):
        ones = torch.ones_like(self.change)
        values = self.replay(torch.cat([ones[None], masks.to(ones)]))
        return values[0].item(), values[1].item(), values[2].item(), values[3:]


def screen(importance, amplitude, *, repeats=12, sizes=(1, 8, 32, 128, 512)):
    """Freeze discovery rankings and all random controls before evaluation."""
    count = len(importance)
    if repeats < 1:
        raise ValueError("Need at least one random group")
    gen = torch.Generator().manual_seed(97141)
    by_effect = importance.argsort(descending=True)
    by_size = amplitude.argsort(descending=True)
    uniform = torch.stack(
        [torch.randperm(count, generator=gen) for _ in range(repeats)]
    )
    groups = {}
    for size in sizes:
        if size >= count:
            continue
        if size <= 0:
            raise ValueError("Expected positive group sizes")
        chosen = torch.zeros(count).scatter_(0, by_effect[:size], 1)
        groups[f"top-{size}"] = chosen[None]
        groups[f"omit-{size}"] = (1 - chosen)[None]
        groups[f"large-{size}"] = torch.zeros(count).scatter_(0, by_size[:size], 1)[
            None
        ]
        groups[f"random-{size}"] = torch.zeros(repeats, count).scatter_(
            1, uniform[:, :size], 1
        )
    if not groups:
        raise ValueError("No subsets fit this layer")
    return groups


def summarize(held):
    def series(k):
        return {sid: {"margin": s["margin"][k]} for sid, s in held.items()}

    result = {}
    for k in next(iter(held.values()))["margin"]:
        result[k] = {
            "mean": np.mean([s["margin"][k] for s in held.values()]).item(),
            "recovery": bootstrap_delta(series("redirect"), series(k), "margin"),
        }
        if k.startswith("top-"):
            for name in ("random", "large"):
                control = k.replace("top", name)
                result[k][f"vs_{name}"] = bootstrap_delta(
                    series(control), series(k), "margin"
                )
    return result


def investigate(model, trials, count, layer=1, points=16, repeats=12):
    if count < 2:
        raise ValueError("Expected separate discovery and evaluation songs")
    discovery, held = {}, {}
    effect, magnitude = [], []
    for i, (sid, raw, trial) in enumerate(trials):
        if sid in discovery or sid in held:
            raise ValueError("Repeated song")
        q = Query(model, raw, trial, layer)
        if i < count // 2:
            contributions, error = q.rank(points)
            effect.append(contributions)
            magnitude.append(q.magnitude)
            discovery[sid] = {**trial, "integral_error": error}
        else:
            if i == count // 2:
                importance = torch.stack(effect).mean(0)
                amplitude = torch.stack(magnitude).mean(0)
                groups = screen(importance, amplitude, repeats=repeats)
                masks = torch.cat(list(groups.values()))
                sizes = list(map(len, groups.values()))
            a, b, all_, patched = q.check(masks)
            margin = {"original": a, "redirect": b, "full": all_}
            margin.update(
                {
                    k: p.mean().item()
                    for k, p in zip(groups, patched.split(sizes), strict=True)
                }
            )
            held[sid] = {**trial, "margin": margin}
        if (i + 1) % 16 == 0:
            print(i + 1, sid, flush=True)
    if len(held) + len(discovery) != count:
        raise ValueError("Wrong number of songs")
    return {
        "layer": layer,
        "points": points,
        "random_repeats": repeats,
        "channels": len(importance),
        "ranked_zero_based": importance.argsort(descending=True).tolist(),
        "contribution": importance.tolist(),
        "amplitude": amplitude.tolist(),
        "discovery": discovery,
        "evaluation": held,
        "summary": summarize(held),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--points", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.outline or not run["references"] or sha(args.weights) != digest:
        parser.error("Choose a stable outline checkpoint with references")
    model.requires_grad_(False)
    trials = examples(
        args.cache, codec, args.overlap, model.context, args.count, find=candidates
    )
    findings = investigate(
        model, trials, args.count, args.layer, args.points, args.repeats
    )
    write(args.out, {"weights": digest, "step": step, **findings})
    print(findings["channels"], findings["ranked_zero_based"][:8])
    print(
        "Maximum integral error",
        max(v["integral_error"] for v in findings["discovery"].values()),
    )
    for name, result in findings["summary"].items():
        print(name, round(result["mean"], 4), result["recovery"])


if __name__ == "__main__":
    main()
