"""Continue a specific drum intro using the same seeds after each intervention."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.panel import register, save_sample
from src.music_corpus import tokenizer


@contextmanager
def treatment(model, drum, mode, amount):
    entered = False

    def observe(module, args):
        nonlocal entered
        x = args[0]
        entered = entered or bool(
            ((x[..., 0] == model.note) & (x[..., 2] != drum)).any()
        )

    def cost(module, args, scores):
        if not entered:
            scores = scores.clone()
            scores[..., model.labels[2, drum]] -= amount
        return scores

    handles = []
    try:
        if mode == "entry":
            handles.append(
                model.backbone.embed_tokens.register_forward_pre_hook(observe)
            )
            handles.append(model.heads[1].register_forward_hook(cost))
        elif mode != "clean":
            layer, head = map(int, mode.split("."))
            a = model.backbone.layers[layer - 1].self_attn
            if layer < 1 or not 1 <= head <= a.config.num_attention_heads:
                raise ValueError("Invalid attention head")
            start = (head - 1) * a.head_dim

            def drop(module, args):
                y = args[0].clone()
                y[..., start : start + a.head_dim] = 0
                return (y,)

            handles.append(a.o_proj.register_forward_pre_hook(drop))
        yield
    finally:
        for h in handles:
            h.remove()


def describe(x, bar, note, drum):
    idx = np.cumsum(x[:, 0] == bar)
    pitched = (x[:, 0] == note) & (x[:, 2] != drum)
    present = sorted(set(idx[pitched].tolist()))
    return {
        "entry": bool(present),
        "first": present[0] if present else None,
        "active": len(present),
        "sustained": len(present) >= 4,
        "notes": int(pitched.sum()),
        "bars": int(idx[-1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["8.7", "entry"])
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--span", type=int, default=16)
    parser.add_argument("--cost", type=float, default=3.0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, v = checkpoint(args.weights)
    tok = tokenizer()
    digest = sha(args.weights)
    if (
        tok.vocab != v
        or read(args.sample.parent / "panel.json")["weights_sha256"] != digest
    ):
        parser.error("Choose the original weights for this example")
    with np.load(args.sample, allow_pickle=False) as d:
        rows = d["rows"]
    split = np.flatnonzero(rows[:, 0] == model.bar)[args.bars]
    prefix = rows[:split]
    drum = v["Program_-1"]
    if set(prefix[prefix[:, 0] == model.note, 2]) != {drum}:
        parser.error("Choose an intro with only drum attacks")
    seeds = list(range(4401, 4401 + args.count))
    modes = ["clean", *args.modes]
    summary = {}
    by_song = {}
    for mode in modes:
        folder = args.out / mode
        register(
            folder,
            {
                "sample": sha(args.sample),
                "weights_sha256": digest,
                "bars": args.bars,
                "span": args.span,
                "mode": mode,
                "seeds": seeds,
                "cost": args.cost,
                "code": sha(Path(__file__)),
                "threads": args.threads,
            },
        )
        data = {}
        for seed in seeds:
            path = folder / f"sample-{seed}"
            if path.with_suffix(".json").exists():
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
                    y = d["rows"]
            else:
                with treatment(model, drum, mode, args.cost):
                    y = np.array(
                        model.generate(
                            model.context, seed, history=prefix, new_bars=args.span
                        ),
                        dtype=np.int16,
                    )
                save_sample(path, y, tok, seed)
            np.testing.assert_array_equal(prefix, y[:split])
            data[str(seed)] = describe(y[split:], model.bar, model.note, drum)
        by_song[mode] = data
        result = {}
        for metric in ("entry", "sustained", "active", "notes", "bars"):
            result[metric] = float(np.mean([v[metric] for v in data.values()]))
            if mode != "clean":
                result[metric + "_delta"] = bootstrap_delta(
                    by_song["clean"], data, metric
                )
        summary[mode] = result
        print(mode, result, flush=True)
        write(args.out / "results.json", {"summary": summary, "by_song": by_song})


if __name__ == "__main__":
    main()
