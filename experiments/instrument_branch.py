"""Replay a sampled song and close its sorted palette before the sound effects."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.effect_audit import FIRST_EFFECT
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import checkpoint, save_generated, verify_sample
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler


def palettes(raw):
    """Keep the plan and all earlier declarations, including percussion."""
    starts = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    if not len(starts) or np.any(raw[2 : starts[0], sc.KIND] != sc.DECLARE):
        raise ValueError("Expected declarations followed by the first bar")
    intro = raw[: starts[0]]
    programs = intro[2:, sc.A].astype(int) - 2
    effects = np.flatnonzero(programs >= FIRST_EFFECT)
    if not len(effects) or not np.any((programs >= 0) & (programs < FIRST_EFFECT)):
        raise ValueError("Need both pitched instruments and sound effects")
    if np.any(np.diff(programs) <= 0):
        raise ValueError("Unexpected palette order")
    return intro, intro[: 2 + effects[0]]


class FirstBar(ScoreSampler):
    """Synchronize the noise starting at the first meter choice in both draws."""

    intervention = None
    meter_rng = None

    def draw(self, scores, allowed, **kwargs):
        if kwargs.get("field", 0) or self.meter_rng is not None:
            return super().draw(scores, allowed, **kwargs)
        if self.intervention is not None:
            prefix, state = self.intervention
            if len(self.state.rows) == len(prefix):
                if sc.BAR not in allowed or not np.array_equal(self.state.rows, prefix):
                    raise ValueError("Music diverged before the intervention")
                self.rng.set_state(state)
                self.meter_rng = self.rng.get_state()
                return super().draw(scores, [sc.BAR], **kwargs)
        result = super().draw(scores, allowed, **kwargs)
        if result == sc.BAR:
            self.meter_rng = self.rng.get_state()
        return result


def paired(decoder, seed, policy, limit, source, batch):
    if batch < 2:
        raise ValueError("Use a panel with at least two streams per batch")
    intro, short = palettes(source)
    seeds = [seed] * batch
    preview = decoder.generate(
        seeds, policy, len(intro) + 1, trace=False, sampler=FirstBar
    )
    raw, ctrl, _ = preview[0]
    if not np.array_equal(raw, source[: len(intro) + 1]) or ctrl.meter_rng is None:
        raise ValueError("The original palette could not be replicated")
    choices = iter([None, (short, ctrl.meter_rng)] + [None] * (batch - 2))

    def factory(*args, **kwargs):
        sampler = FirstBar(*args, **kwargs)
        sampler.intervention = next(choices)
        return sampler

    control, edited, *_ = decoder.generate(
        seeds, policy, limit, trace=False, sampler=factory
    )
    if not np.array_equal(control[0], source):
        raise ValueError("Baseline failed to replay the saved song")
    if (
        not np.array_equal(edited[0][: len(short)], short)
        or edited[0][len(short), sc.KIND] != sc.BAR
        or not torch.equal(control[1].meter_rng, edited[1].meter_rng)
    ):
        raise ValueError("The palette or meter noise changed unexpectedly")
    return edited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    manifest = read(args.panel / "panel.json")
    if (
        manifest.get("backbone_device") != "cpu"
        or args.seed not in manifest["seeds"]
        or sha(args.weights) != manifest["weights_sha256"]
        or any(sha(Path(k)) != v for k, v in manifest["sampler"].items())
    ):
        parser.error("Use a stable CPU checkpoint and the original sampler")
    torch.set_num_threads(manifest["threads"])
    src = args.panel / f"sample-{args.seed}"
    before = verify_sample(src, args.seed)
    with np.load(src.with_suffix(".score.npz"), allow_pickle=False) as data:
        source = data["score"]
    intro, short = palettes(source)
    model, codec, _, step = checkpoint(args.weights)
    batch = manifest["batch"]
    offset = manifest["seeds"].index(args.seed) // batch * batch
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / src.name
    if args.out.resolve() == args.panel.resolve() or path.with_suffix(".json").exists():
        parser.error("Choose a fresh destination for the intervention")
    edited, sampler, _ = paired(
        BatchedDecoder(model, codec),
        args.seed,
        Policy(**manifest["policy"]),
        manifest["max_steps"],
        source,
        min(batch, len(manifest["seeds"]) - offset),
    )
    info = {
        "intervention": "close_palette_before_effects",
        "removed": (intro[len(short) :, sc.A] - 2).tolist(),
        "original_rows_sha256": before["rows_sha256"],
        "reproduced_original": True,
        "shared_meter_rng": True,
        "weights_sha256": manifest["weights_sha256"],
        "step": step,
    }
    save_generated(path, args.seed, edited, sampler, info=info)
    after = verify_sample(path, args.seed)
    write(args.out / "branch.json", {"before": before, "after": after})
    print(info["removed"], before["notes"], after["notes"], after["bars"])


if __name__ == "__main__":
    main()
