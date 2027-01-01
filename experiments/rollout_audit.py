"""Screen the free continuations against training after removing the shared prompt."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.line_overlap import VERSION, evaluate, training
from experiments.listen_blind import load
from experiments.motif import Timeline
from src import score_codec as sc


def continuations(folder, codec, recorded=False):
    results = read(folder / "result.json")
    spec = results["manifest"]
    start, horizon = spec["start"], spec["horizon"]
    if start != 17 or horizon != 32:
        raise ValueError("Expected a 16-bar prompt and 32-bar continuation")
    for sid in results["songs"]:
        raw = load(folder, sid)[0 if recorded else 1]
        # Expand references *before* removing the source of a quoted part.
        score = codec.decode(raw[:, :5], partial=True)
        bars = np.flatnonzero(score[:, 0] == codec.bar)
        # The rollout ends just inside a new bar, or inside a truncated one.
        if len(bars) < start or len(bars) > start + horizon:
            raise ValueError("Unexpected continuation boundaries")
        yield sid, score[bars[start - 1] : bars[-1]]


def readers(folders, codec):
    result = {"recorded": lambda: continuations(folders[0], codec, True)}
    for folder in folders:
        result[str(folder)] = lambda f=folder: continuations(f, codec)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        digest = str(data["source_sha256"])
        targets = readers(args.folders, sc.ScoreCodec(vocab))
        reports = evaluate(
            Timeline(vocab),
            targets,
            training(args.cache, data["train_lengths"]),
            32,
            cached=set(targets),
        )
    write(args.out, {"version": VERSION, "corpus": digest, "panels": reports})


if __name__ == "__main__":
    main()
