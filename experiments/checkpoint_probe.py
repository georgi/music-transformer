"""Track the same validation-prefix interventions over pretraining checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.inspect_compound import load_validation
from experiments.instruments import instrument_probe, pooled
from experiments.intervene import repeated_probe
from src.compound_model import CompoundModel
from src.event_data import normalize
from src.pretraining import read_checkpoint


def run(weights, cache, out, *, count=96):
    state = read_checkpoint(weights)
    step = state["step"]
    digest = sha(weights)
    view = state["run"].get("view", "original")
    name = f"probe-{step:05d}"
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{name}.json"
    if path.exists():
        if json.loads(path.read_text())["sha256"] != digest:
            raise ValueError("A different checkpoint was probed at this step")
        return
    model = CompoundModel(**state["spec"]).eval()
    model.load_state_dict(state["model"])
    vocab = state["spec"]["vocab"]
    counts = [1, 2, 4, 8, 16, 32, 64]
    repeat = {}
    inst = {}
    for key, x in load_validation(cache, vocab, count, 2048):
        # Expose every model to the identical raw freeze stress test, even
        # when this includes duplicate notes outside its training support.
        idx = (x[:640, 0] == model.note).nonzero().flatten()
        if len(idx) < 16:
            continue
        repeat[key] = repeated_probe(model, x[: int(idx[len(idx) // 2]) + 1], counts)
        inst[key] = instrument_probe(
            model, torch.as_tensor(normalize(x.numpy(), vocab, view))
        )
    stats = {}
    for policy in ("normal-1.0", "normal-0.95", "no_memory-1.0"):
        p = np.array([r[policy]["same_row"] for r in repeat.values()])
        stats[policy] = {
            "mean": p.mean(0).tolist(),
            "forced": (p >= 0.999999).sum(0).tolist(),
        }
    result = {
        "step": step,
        "sha256": digest,
        "view": view,
        "full_validation": state["full_loss"],
        "counts": counts,
        "summary": stats,
        "samples": len(repeat),
        "repeat": repeat,
        "instruments": inst,
        "late": pooled(inst, "late"),
        "intro": pooled(inst, "intro"),
    }
    path.write_text(json.dumps(result, allow_nan=False))
    print(
        step,
        view,
        len(repeat),
        state["full_loss"],
        np.round(stats["normal-1.0"]["mean"], 4),
        stats["normal-0.95"]["forced"],
        round(result["late"]["0.95,1.0"]["expected"], 2),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.weights, args.cache, args.out, count=args.count)


if __name__ == "__main__":
    main()
