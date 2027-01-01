"""Resample the last few bars from fixed model-generated prefixes.

Three trajectories start with the same token prefix, self-generated plan,
grammar and fresh RNG seed. Compare a true countdown, a saturated countdown,
and saturation with a single MLP restored. The donor processes the receiving
branch's actual history. It cannot see the other branch or any future notes.
"""

import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import analyze_panel, bootstrap_delta
from experiments.panel import register
from experiments.score_panel import checkpoint, compound_rows, save_generated
from experiments.texture import Grid
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler

MODES = ("clock", "blind", "restore")


@contextmanager
def no_countdown(model, layer=None, restore=None):
    """Saturate the remaining-bar embedding, leaving the grammar unchanged."""

    def switch(module, inputs):
        (ids,) = inputs
        if ids.size(-1) != 8 or not (ids[..., -1] > model.left).all():
            raise ValueError("Expected detail rows with countdown embeddings")
        switched = ids.clone()
        switched[..., -1] = model.left + sc.FINAL_BARS + 1
        return (switched,)

    handles = [model.backbone.embed_tokens.register_forward_pre_hook(switch)]
    if restore is not None:
        handles.append(layer.register_forward_hook(lambda m, x, y: restore))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def merge_end(logits, temperature):
    """Preserve P(BAR)+P(EOS) at the declared last bar, before legal sampling."""
    out = logits.float().clone()
    out[..., sc.EOS] = temperature * torch.logaddexp(
        out[..., sc.EOS] / temperature, out[..., sc.BAR] / temperature
    )
    out[..., sc.BAR] = -torch.inf
    return out


@torch.inference_mode()
def branch(model, codec, prefix, policy, seed, mode, layer=1, *, merge=False):
    if mode not in MODES or not 1 <= layer <= len(model.backbone.layers):
        raise ValueError("Invalid intervention")
    learner = ScoreSampler(model, codec, seed, policy).prime(prefix)
    event_hook = None
    if merge:

        def finish(module, inputs, out):
            state = learner.state
            if state.bar == state.length and sc.EOS in state.kinds():
                return merge_end(out, policy.temperature)
            return out

        event_hook = model.event_head.register_forward_hook(finish)
    try:
        return suffix(model, codec, prefix, policy, seed, mode, layer, learner)
    finally:
        if event_hook:
            event_hook.remove()


def suffix(model, codec, prefix, policy, seed, mode, layer, learner):
    if mode == "clock":
        return learner.generate(), learner
    if mode == "blind":
        with no_countdown(model):
            return learner.generate(), learner
    shadow = ScoreSampler(model, codec, seed, policy).prime(prefix)
    target = model.backbone.layers[layer - 1].mlp
    while not learner.state.ended and len(learner.state.rows) < model.context:
        # Both caches have read exactly the same notes.
        values = []
        handle = target.register_forward_hook(
            lambda m, x, y, sink=values: sink.append(y)
        )
        try:
            _, shadow.cache = model.step(learner.state.rows[-1], shadow.cache)
        finally:
            handle.remove()
        (patch,) = values
        with no_countdown(model, target, patch):
            learner.advance()
    return np.asarray(learner.state.rows, dtype=np.int16), learner


def measure(rows, grid, bars):
    """Use the declared last bar, even when it contains no pitched notes."""
    zero = {
        "complete": False,
        "silent_end": None,
        "attacks": None,
        "last_attack_space": None,
        "last_attack_hold": None,
        "last_attack_velocity": None,
        "previous_attacks": None,
    }
    starts = np.flatnonzero(rows[:, 0] == grid.bar)
    if len(starts) != bars or rows[-1, 0] != grid.vocab["EOS_None"]:
        return zero
    bar = (rows[:, 0] == grid.bar).cumsum()
    pitched = (rows[:, 0] == grid.note) & (grid.program[rows[:, 2]] != -1)
    final = rows[pitched & (bar == bars)]
    result = {
        **zero,
        "complete": True,
        "silent_end": not len(final),
        "attacks": len(final),
        "previous_attacks": float(
            (pitched & (bar < bars) & (bar >= bars - 4)).sum() / 4
        ),
    }
    if len(final):
        tick = grid.position[final[:, 1]]
        notes = final[tick == max(tick)]
        length = grid.meter[rows[starts[-1] + 1, 0]]
        result["last_attack_space"] = float((length - max(tick)) / 4)
        result["last_attack_hold"] = float(np.median(grid.duration[notes[:, 5]]) / 4)
        velocity = {
            i: int(k.split("_")[1])
            for k, i in grid.vocab.items()
            if k.startswith("Velocity_")
        }
        result["last_attack_velocity"] = float(
            np.mean([velocity[v] for v in notes[:, 4]])
        )
    return result


def compare(panels):
    return {
        name: {
            field: bootstrap_delta(panels["blind"]["songs"], panel["songs"], field)
            for field in next(iter(panel["songs"].values()))
        }
        for name, panel in panels.items()
        if name != "blind"
    }


def prefixes(root, codec, bars):
    panel = read(root / "panel.json")
    prefix = {}
    skipped = {}
    for seed in panel["seeds"]:
        base = root / f"sample-{seed}"
        with np.load(base.with_suffix(".score.npz"), allow_pickle=False) as d:
            raw = d["score"]
        report = read(base.with_suffix(".json"))
        if (
            hashlib.sha256(compound_rows(raw, codec).tobytes()).hexdigest()
            != report["rows_sha256"]
        ):
            raise ValueError("Source events do not match report")
        starts = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
        if not report["eos"]:
            skipped[seed] = "Unfinished"
        elif len(starts) < bars + 4:
            skipped[seed] = "Too short"
        else:
            prefix[seed] = raw[: starts[-bars] + 1].copy()
    if not prefix:
        raise ValueError("No complete generated prefixes")
    return prefix, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--prefixes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bars", type=int, default=4)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument(
        "--merge-boundary",
        action="store_true",
        help="Treat a request for the next bar as EOS in the last measure only",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--offset", type=int, default=403000)
    args = parser.parse_args()
    if not 1 <= args.bars <= sc.FINAL_BARS:
        parser.error("Choose between one and sixteen final bars")
    torch.set_num_threads(args.threads)
    source = read(args.prefixes / "panel.json")
    digest = sha(args.weights)
    if source["weights_sha256"] != digest or source["architecture"] != "score":
        parser.error("Match the prefix and generation weights")
    model, codec, _, step = checkpoint(args.weights)
    grid = Grid(codec.vocab)
    policy = Policy(**source["policy"])
    prefix, skipped = prefixes(args.prefixes, codec, args.bars)
    records = {m: [] for m in MODES}
    for mode in MODES:
        register(
            args.out / mode,
            {
                **source,
                "step": step,
                "trace": False,
                "capture": 0,
                "branch": mode,
                "prefix_digests": {
                    str(s): hashlib.sha256(x.tobytes()).hexdigest()
                    for s, x in prefix.items()
                },
                "resampled_bars": args.bars,
                "restore_layer": args.layer,
                "merge_boundary": args.merge_boundary,
                "seed_offset": args.offset,
                "seeds": list(prefix),
                "threads": args.threads,
                "branch_sampler": {
                    p.name: sha(p)
                    for p in (
                        Path(__file__),
                        Path("src/score_sampling.py"),
                        Path("src/score_model.py"),
                    )
                },
            },
        )
    for seed, x in prefix.items():
        for mode in MODES:
            path = args.out / mode / f"sample-{seed}"
            if not path.with_suffix(".json").exists():
                raw, sampler = branch(
                    model,
                    codec,
                    x,
                    policy,
                    seed + args.offset,
                    mode,
                    args.layer,
                    merge=args.merge_boundary,
                )
                np.testing.assert_array_equal(raw[: len(x)], x)
                save_generated(
                    path,
                    seed,
                    raw,
                    sampler,
                    info={"branch": mode, "suffix_seed": seed + args.offset},
                )
                del sampler
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
                rows = d["rows"]
            records[mode].append((seed, measure(rows, grid, int(x[1, sc.A]))))
    panels = {m: analyze_panel(v) for m, v in records.items()}
    paired = compare(panels)
    write(
        args.out / "summary.json",
        {
            "weights": digest,
            "step": step,
            "bars": args.bars,
            "layer": args.layer,
            "merge_boundary": args.merge_boundary,
            "skipped": skipped,
            "panels": panels,
            "paired": paired,
        },
    )
    for k, v in panels.items():
        print(k, v["count"], {f: round(a["mean"], 3) for f, a in v["stats"].items()})


if __name__ == "__main__":
    main()
