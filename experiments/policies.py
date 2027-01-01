"""Interventions on the existing sampler. No changes to training or weights."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.panel import SEEDS, register, save_sample
from src.music_corpus import tokenizer


@contextmanager
def sampler_adjustment(
    model, *, program_prior=0.0, intro_prior=0.0, intro_bars=8, attributes=1.0, ramp=0
):
    """Apply a fixed logit cost to as-yet unheard instruments.

    The sampler feeds back the realized row exactly once, even when a proposed
    duplicate was discarded. Track only that row. The first instrument is free.
    """
    if not attributes > 0 or intro_bars < 0 or ramp < 0:
        raise ValueError("Invalid attribute scale or intro length")
    seen = torch.zeros(
        len(model.fields[2]), dtype=torch.bool, device=model.labels.device
    )
    bar = 0

    def track(module, args):
        nonlocal bar
        x = args[0]
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 6:
            raise ValueError("Requires cached generation with one song at a time")
        if x.shape[1] > 1:
            bar += int((x[0, :, 0] == model.bar).sum())
            mask = x[0, :, 0] == model.note
            seen[model.labels[2, x[0, mask, 2]]] = True
            return
        if x[0, 0, 0] == model.bar:
            bar += 1
        if x[0, 0, 0] == model.note:
            seen[model.labels[2, x[0, 0, 2]]] = True

    def instrument(module, args, output):
        penalty = intro_prior if bar <= intro_bars else program_prior
        if ramp:
            penalty *= min(1.0, (int(seen.sum()) / ramp) ** 2)
        return (
            output - (~seen).to(output.dtype) * penalty
            if penalty and seen.any()
            else output
        )

    def attr(module, args, output):
        return output / attributes

    handles = [
        model.backbone.embed_tokens.register_forward_pre_hook(track),
        model.heads[1].register_forward_hook(instrument),
    ]
    if attributes != 1.0:
        handles += [head.register_forward_hook(attr) for head in model.heads[2:]]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=SEEDS, default="development")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--prior", type=float, default=3.0)
    parser.add_argument(
        "--ramp",
        type=int,
        default=0,
        help="Increase the logit cost gradually as the ensemble grows",
    )
    parser.add_argument("--intro-prior", type=float, default=0.75)
    parser.add_argument("--intro-bars", type=int, default=8)
    parser.add_argument("--attributes", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    seeds = args.seeds if args.seeds else SEEDS[args.panel]
    model, vocab = checkpoint(args.weights)
    tok = tokenizer()
    if tok.vocab != vocab:
        raise ValueError("Incompatible tokenizer")
    intervention = {
        "program_prior": args.prior,
        "ramp": args.ramp,
        "intro_prior": args.intro_prior,
        "intro_bars": args.intro_bars,
        "attributes": args.attributes,
    }
    policy = {
        "max_steps": args.limit,
        "temperature": args.temperature,
        "top_p": 1.0,
        "max_simultaneous": 32,
    }
    register(
        args.out,
        {
            "weights_sha256": sha(args.weights),
            "seeds": seeds,
            "policy": policy,
            "adjustment": intervention,
            "torch": str(torch.__version__),
            "threads": args.threads,
            "sampler": sha(Path("src/compound_model.py")),
            "intervention_code": sha(Path(__file__)),
        },
    )
    for seed in seeds:
        path = args.out / f"sample-{seed}"
        if path.with_suffix(".json").exists() and path.with_suffix(".npz").exists():
            continue
        with sampler_adjustment(model, **intervention):
            rows = model.generate(seed=seed, **policy)
        save_sample(path, rows, tok, seed)


if __name__ == "__main__":
    main()
