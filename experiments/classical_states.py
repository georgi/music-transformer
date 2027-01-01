"""Freeze the classical player and collect causal states at each barline.

Run with python -m experiments.classical_states. Cache only the rows needed by
the motif probe. The labels are derived separately, never given to the model.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.classical_evaluate import TARGET, load, songs
from src import score_codec as sc

ROOT = Path("data/research/classical")
CACHE = ROOT / "motif-states"
VIEWS = ("input", "middle", "before", "after", "pooled")
VERSION = 1


def selected(row, split):
    """Fixed training sample chosen from the score digest, before considering labels."""
    if split not in ("train", "validation"):
        raise ValueError("This diagnostic uses train and validation only")
    return (
        split == "validation"
        or int(hashlib.sha256(row["digest"].encode()).hexdigest(), 16) % 8 == 0
    )


def windows(root, c, context, split):
    for row, packed in songs(root, c, split):
        if selected(row, split):
            for i, (block, section) in enumerate(c.sections(packed, context)):
                yield row, i, block, section


@torch.inference_mode()
def states(model, block, *, check_prefix=False):
    """'before' includes the current meter and no parts in the bar. 'after' has seen them."""
    rows = torch.as_tensor(block[:-1], dtype=torch.long)[None]
    bars = torch.where(rows[0, :, sc.KIND] == sc.BAR)[0]
    ends = torch.cat([bars[1:], bars.new_tensor([rows.size(1)])]) - 1
    middle = []

    def record(module, args, out):
        values = out[0] if isinstance(out, tuple) else out
        middle.append(values[0, bars])

    layers = model.backbone.layers
    inputs = model.contextualize(rows)
    hook = layers[(len(layers) - 1) // 2].register_forward_hook(record)
    try:
        last = model.decode_embeddings(inputs, rows).last_hidden_state[0]
    finally:
        hook.remove()
    if len(middle) != 1:
        raise ValueError("Missing or repeated middle layer")
    sums = torch.cat([last.new_zeros((1, last.size(-1))), last.float().cumsum(0)])
    pooled = (sums[ends + 1] - sums[bars]) / (ends + 1 - bars)[:, None]
    out = torch.stack([inputs[0, bars], middle[0], last[bars], last[ends], pooled])
    if check_prefix:
        # A standalone prefix must give the same reading despite omitting the target bar's notes.
        t = int(bars[len(bars) // 3])
        prefix = rows[:, : t + 1]
        torch.testing.assert_close(
            last[t], model.hidden(prefix)[0, -1], atol=2e-4, rtol=3e-4
        )
    compact = out.half()
    if not torch.isfinite(compact).all():
        raise ValueError("Nonfinite state")
    return compact.numpy()


def extract(path, cache, *, root=TARGET, threads=3):
    torch.set_num_threads(threads)
    model, c, meta = load(path, root)
    cache.mkdir(parents=True, exist_ok=True)
    spec = {
        **meta,
        "context": model.context,
        "rotary": model.rotary,
        "layers": len(model.backbone.layers),
        "bar_memory": model.form is not None,
        "views": list(VIEWS),
        "version": VERSION,
    }
    spec_path = cache / "spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError(
            "Use a separate cache for a different checkpoint or extraction"
        )
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(spec, flush=True)
    for split in ("validation", "train"):
        start = monotonic()
        count = total = 0
        for row, i, block, _ in windows(root, c, model.context, split):
            name = cache / f"{row['digest']}-{i}.npy"
            if not name.exists():
                features = states(model, block, check_prefix=count == 0)
                tmp = name.with_suffix(".tmp")
                with tmp.open("wb") as out:
                    np.save(out, features, allow_pickle=False)
                tmp.replace(name)
            total += len(block) - 1
            count += 1
            if count % 30 == 0:
                print(split, count, total, round(monotonic() - start, 1), flush=True)
        print(split, "done", count, total, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=ROOT / "score-v1" / "best.pt")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    extract(args.weights, args.cache, threads=args.threads)
