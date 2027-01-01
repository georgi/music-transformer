"""Re-sample a passage with the same random draws after editing its plan.

The original must regenerate exactly. On the second take, change only
the lag fields of specified outline lines to NEW. On the third, keep the
edited plan visible to attention but restore the original projected
vectors for those lines at the moment of performance. A fourth take
restores just one layer's MLP output per event from an original-plan
shadow model that consumes exactly the notes the edited model plays.
The same RNG state starts each continuation. Event counts may diverge
after a changed draw.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.panel import register
from experiments.score_panel import checkpoint, save_generated, verify_sample
from src import outline as ol
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler

TAKES = ("original", "new", "projected", "mlp")


def through(sampler, end, *, shadow=None, layer=1):
    """Stop when the next bar header arrives, before writing that bar."""
    while not sampler.state.ended and len(sampler.state.rows) < sampler.model.context:
        if shadow is None:
            sampler.advance()
        else:
            module = sampler.model.backbone.layers[layer - 1].mlp
            values = []
            handle = module.register_forward_hook(
                lambda m, x, y, sink=values: sink.append(y)
            )
            try:
                _, shadow.cache = sampler.model.step(
                    sampler.state.rows[-1], shadow.cache
                )
            finally:
                handle.remove()
            (value,) = values
            handle = module.register_forward_hook(lambda m, x, y, v=value: v)
            try:
                sampler.advance()
            finally:
                handle.remove()
        if sampler.state.bar > end:
            return np.asarray(sampler.state.rows[:-1], dtype=np.int16)
    if not sampler.state.ended:
        raise ValueError("The continuation exceeded its context")
    return np.asarray(sampler.state.rows, dtype=np.int16)


@torch.inference_mode()
def trial(model, codec, raw, seed, policy, start, end, *, layer=1):
    if model.training or not model.outline:
        raise ValueError("Use an evaluated model with an outline")
    if not 1 <= layer <= len(model.backbone.layers):
        raise ValueError("Choose an existing layer")
    bars = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    outline = np.flatnonzero(raw[:, sc.KIND] == ol.OUTLINE)
    if not 1 <= start <= end <= len(bars) or len(outline) < end:
        raise ValueError("Choose bars within the generated piece")
    stop = int(bars[start - 1]) + 1
    before = raw[:stop].copy()
    indices = outline[start - 1 : end]
    changed = before.copy()
    changed[indices, sc.A] = sc.NEW
    if np.array_equal(before, changed):
        raise ValueError("The selected passage has no planned recalls")
    clean = ScoreSampler(model, codec, seed, policy)
    if not np.array_equal(clean.generate(stop), before):
        raise ValueError("Original prefix did not reproduce")
    rng = clean.rng.get_state().clone()
    # Take the projected vector from the actual incremental generation.
    memory = {i: clean.cache[2][-i].clone() for i in range(start, end + 1)}
    for mode in TAKES:
        prefix = before if mode == "original" else changed
        sampler = ScoreSampler(model, codec, seed, policy).prime(prefix)
        sampler.rng.set_state(rng)
        if mode == "projected":
            for bar, v in memory.items():
                sampler.cache[2][-bar] = v
        shadow = clean if mode == "mlp" else None
        generated = through(sampler, end, shadow=shadow, layer=layer)
        if mode == "original":
            limit = int(bars[end]) if end < len(bars) else len(raw)
            if not np.array_equal(generated, raw[:limit]):
                raise ValueError("The original continuation failed to reproduce")
        decisions = [
            {
                "bar": int(r[sc.MEASURE]),
                "program": int(r[sc.A]) - 2,
                "lag": int(r[sc.B]) - sc.NEW,
            }
            for r in generated[stop:]
            if r[sc.KIND] == sc.TRACK
        ]
        yield mode, generated, sampler, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True, help="sample-SEED.mid")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bars", type=int, nargs=2, required=True)
    parser.add_argument("--layer", type=int, default=1)
    args = parser.parse_args()
    source = args.sample.with_suffix("")
    cfg = read(source.parent / "panel.json")
    seed = read(source.with_suffix(".json"))["seed"]
    info = verify_sample(source, seed)
    torch.set_num_threads(cfg["threads"])
    model, codec, _, step = checkpoint(args.weights)
    if sha(args.weights) != cfg["weights_sha256"] or step != cfg["step"]:
        parser.error("Choose the exact checkpoint that generated the sample")
    policy = Policy(**cfg["policy"])
    with np.load(source.with_suffix(".score.npz")) as data:
        raw = data["score"]
    settings = {
        "intervention": "outline_lags",
        "bars": args.bars,
        "seed": seed,
        "source": info["score_sha256"],
        "layer": args.layer,
    }
    register(
        args.out, {**cfg, **settings, "seeds": [seed], "capture": 0, "trace": False}
    )
    result = {}
    for mode, rows, sampler, decisions in trial(
        model, codec, raw, seed, policy, *args.bars, layer=args.layer
    ):
        save_generated(
            args.out / mode, seed, rows, sampler, info={"intervention": mode}
        )
        result[mode] = decisions
        print(mode, [(d["program"], d["lag"]) for d in decisions], flush=True)
    write(args.out / "decisions.json", {**settings, "takes": result})


if __name__ == "__main__":
    main()
