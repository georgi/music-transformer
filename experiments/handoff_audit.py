"""Check that the chosen training edits actually create the measured handoffs."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.ensemble_lines import transfers
from experiments.motif import Timeline
from src import score_codec as sc
from src.score_answers import Answer, Reorchestrate


def changes(grid, original, variant, horizon):
    a, n = grid.lines(original, horizon, from_cache=True)
    b, m = grid.lines(variant, horizon, from_cache=True)
    if n != m:
        raise ValueError("Reorchestration changed the bar count")
    counts = Counter()
    for width in (8, 12):
        x, y = (transfers(parts, width)[0] for parts in (a, b))
        counts[f"original_{width}"] = int(x["handoff"])
        counts[f"variant_{width}"] = int(y["handoff"])
        counts[f"gained_{width}"] = int(y["handoff"] and not x["handoff"])
        counts[f"lost_{width}"] = int(x["handoff"] and not y["handoff"])
        counts[f"moved_change_{width}"] = y["moved"] - x["moved"]
    return counts


def audit(cache, saved, horizon=64):
    with np.load(cache, allow_pickle=False) as d:
        vocab = json.loads(str(d["vocab"]))
        codec, grid = sc.ScoreCodec(vocab), Timeline(vocab)
        edit = Reorchestrate(codec)
        if (
            str(d["source_sha256"]) != saved["corpus"]
            or not saved["checked"]
            or tuple(saved.get("augment", ["answers"])) != ("answers",)
        ):
            raise ValueError("Use the checked handoff audit for this training corpus")
        train = np.split(d["train"], d["train_lengths"].cumsum()[:-1])
    digest = hashlib.sha256()
    total, groups = Counter(), {"existing": Counter(), "added": Counter()}
    ix = 0
    for i, song in enumerate(train):
        if i and i % 500 == 0:
            print(i, ix, total["gained_8"], flush=True)
        for block, section in codec.sections(song, saved["context"]):
            if not block[:, sc.COUNT].sum():
                continue
            item = saved["choices"].get(str(ix))
            ix += 1
            if item is None:
                continue
            record = item.get("answers", {k: v for k, v in item.items() if k != "song"})
            choice = Answer(**record)
            if item["song"] != i or asdict(choice) != record:
                raise ValueError("Misaligned training edit")
            variant = edit.edit(section, choice)
            alt, _ = codec._encode(
                variant, block[0, 0] == sc.CONT, block[-1, 0] == sc.MORE, True
            )
            digest.update((ix - 1).to_bytes(8, "little"))
            digest.update(alt.astype("<i2", copy=False).tobytes())
            total["edits"] += 1
            if choice.start >= horizon:
                continue
            change = changes(grid, section, variant, horizon)
            change["starts"] = 1
            change["inside"] = int(choice.stop <= horizon)
            total.update(change)
            groups["existing" if choice.existing else "added"].update(change)
    if (
        ix != saved["counts"]["windows"]
        or digest.hexdigest() != saved["sha256"]
        or total["edits"] != saved["counts"]["edits"]
    ):
        raise ValueError("Training variants changed")
    return {
        "version": 1,
        "sha256": digest.hexdigest(),
        "horizon": horizon,
        "seed": saved["seed"],
        "windows": ix,
        "counts": dict(total),
        "groups": groups,
    }


def main():
    root = Path("data/research")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=root / "compound.npz")
    p.add_argument("--audit", type=Path, default=root / "answers-audit.json")
    p.add_argument("--out", type=Path, default=root / "handoff-exposure.json")
    p.add_argument("--horizon", type=int, default=64)
    args = p.parse_args()
    if not 1 <= args.horizon <= 256:
        p.error("Choose a horizon from 1 to 256 bars")
    result = audit(args.cache, read(args.audit), args.horizon)
    write(args.out, result)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    main()
