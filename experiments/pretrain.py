"""One controlled, pretraining-only run. No calls to the test set."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers

from src.compound_codec import build_cache
from src.compound_train import train
from src.event_data import VIEWS
from src.pretraining import read_checkpoint


def run(
    root,
    cache,
    *,
    view,
    first=11000,
    steps=22000,
    micro=2,
    seed=37,
    device="cuda",
    full_every=1000,
    save_every=250,
    **overrides,
):
    if not 0 < first <= steps:
        raise ValueError("Invalid training schedule")
    # Keep both stages of the established reference schedule, including its
    # low-rate restart, so an encoding experiment also matches update count.
    prior = 0
    if (root / "last.pt").exists():
        state = read_checkpoint(root / "last.pt")
        prior = state["step"]
        expected = steps if state["run"].get("restart") else first
        if state["run"]["steps"] != expected:
            raise ValueError("Unexpected checkpoint schedule")
        del state
    settings = dict(
        device=device,
        micro=micro,
        seed=seed,
        full_every=full_every,
        save_every=save_every,
        view=view,
        test_at_end=False,
        **overrides,
    )
    if prior < first:
        train(root, cache, steps=first, **settings)
    if steps > first:
        train(root, cache, steps=steps, extend=True, **settings)
    best = read_checkpoint(root / "best.pt")
    print(
        f"Experiment complete {steps} | best {best['step']} | full validation {best['full_loss']:.6f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=VIEWS, required=True)
    parser.add_argument("--out", type=Path, default=Path("compound"))
    parser.add_argument("--data", type=Path, default=Path("lakh.npz"))
    parser.add_argument("--first", type=int, default=11000)
    parser.add_argument("--steps", type=int, default=22000)
    parser.add_argument("--micro", type=int, default=2)
    parser.add_argument("--seed", type=int, default=37)
    args = vars(parser.parse_args())
    device = "cuda"
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0),
                "time": time.time(),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    root = args.pop("out")
    cache = build_cache(args.pop("data"), root / "compound.npz")
    run(root, cache, device=device, **args)


if __name__ == "__main__":
    main()
