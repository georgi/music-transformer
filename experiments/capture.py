"""Save exact pre-MIDI rows and the model's own cached activations, in inference order."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.compound_model import CompoundModel
from src.pretraining import read_checkpoint


def checkpoint(path):
    state = read_checkpoint(path)
    model = CompoundModel(**state["spec"])
    model.load_state_dict(state["model"])
    return model.eval(), state["spec"]["vocab"]


@torch.inference_mode()
def capture(model, seed, top_p, limit, guarded):
    samples = []

    # Forward hooks run before the note is sampled, using only the prefix.
    def keep(module, args, result):
        samples.append(result.last_hidden_state[0, -1].clone())

    handle = model.backbone.register_forward_hook(keep)
    try:
        rows = model.generate(
            limit,
            seed,
            temperature=0.95,
            top_p=top_p,
            max_simultaneous=32 if guarded else None,
        )
    finally:
        handle.remove()
    return np.array(rows, dtype=np.int16), torch.stack(samples).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument("--out", type=Path, default=Path("data/research/activation"))
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    trials = [
        ("frozen7", 7, 0.95, False, 1280),
        ("frozen19", 19, 0.95, False, 1280),
        ("loop19", 19, 1.0, True, 8192),
        ("varied123", 123, 1.0, True, 8192),
        ("varied7", 7, 1.0, True, 8192),
        ("varied42", 42, 1.0, True, 8192),
        ("legacy19", 19, 1.0, False, 8192),
        ("legacy123", 123, 1.0, False, 8192),
    ]
    for name, seed, top_p, guarded, limit in trials:
        path = args.out / f"{name}.npz"
        if path.exists():
            continue
        x, h = capture(model, seed, top_p, limit, guarded)
        ids = x[:, 0]
        np.savez_compressed(
            path, rows=x, hidden=h, seed=seed, top_p=top_p, guarded=guarded
        )
        print(
            name,
            len(x),
            int((ids == model.bar).sum()),
            int((ids == model.note).sum()),
            flush=True,
        )
    (args.out / "vocab.json").write_text(json.dumps(vocab, sort_keys=True))


if __name__ == "__main__":
    main()
