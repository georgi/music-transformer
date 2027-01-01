"""Compare players on identical validation openings, without future instruments."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import export_sample, load, songs
from experiments.classical_listen import locations
from experiments.classical_trial import PLAYERS, ROOT
from experiments.score_panel import verify
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler

GIVEN = 16
LENGTH = 32


def prompt(opening, codec, *, given=GIVEN, length=LENGTH):
    """Derive the plan from the prefix alone. Carry forward its final meter."""
    starts = np.flatnonzero(opening[:, 0] == codec.bar)
    if not 0 < given < length or len(starts) != given:
        raise ValueError("Provide only the specified opening bars")
    blank = opening[starts[-1] : starts[-1] + 2]
    padded = np.concatenate((opening, np.tile(blank, (length - given, 1))))
    (score,) = codec.windows(padded)
    boundary = np.flatnonzero(score[:, sc.KIND] == sc.BAR)[given]
    return score[: boundary + 1]


def openings(codec):
    """One validation example per collection, chosen by median prefix note count."""
    by_source = defaultdict(list)
    for row, packed in songs(TARGET, codec, "validation"):
        if row["bars"] < LENGTH:
            continue
        start = np.flatnonzero(packed[:, 0] == codec.bar)[GIVEN]
        opening = packed[:start]
        count = int((opening[:, 0] == codec.note).sum())
        if count:
            by_source[row["source"]].append((count, row, opening))
    for source in sorted(by_source):
        examples = sorted(by_source[source], key=lambda x: (x[0], x[1]["digest"]))
        count, row, opening = examples[len(examples) // 2]
        yield row, prompt(opening, codec), count


@torch.inference_mode()
def generate(root, player, threads=3):
    torch.set_num_threads(threads)
    model, codec, meta = load(root / PLAYERS[player][1] / "best.pt", TARGET)
    dest = root / "continuations" / player
    dest.mkdir(exist_ok=True, parents=True)
    policy = Policy(length=LENGTH, temperature=0.95)
    entries = []
    for seed, (row, prefix, count) in enumerate(openings(codec), 919):
        source = row["source"]
        print(player, source, count, flush=True)
        sampler = ScoreSampler(model, codec, seed, policy).prime(prefix)
        raw = sampler.generate()
        verify(raw, codec)
        if not np.array_equal(raw[: len(prefix)], prefix):
            raise ValueError("Generation changed the given music")
        packed = codec.decode(raw, partial=True)
        starts, hits = locations(packed, codec)
        if len(starts) != LENGTH + 1:
            raise ValueError("Incomplete continuation")
        np.savez_compressed(dest / f"{source}.npz", score=raw)
        info = export_sample(packed, codec, dest / f"{source}.mid")
        entries.append(
            {
                "source": source,
                "work": row["file"],
                "digest": row["digest"],
                "prefix_sha256": hashlib.sha256(prefix.tobytes()).hexdigest(),
                "prefix_notes": count,
                "seed": seed,
                "handoff_seconds": starts[GIVEN],
                "bars_seconds": starts,
                "returns": [h for h in hits if h["target"] > GIVEN],
                **info,
            }
        )
    report = {
        **meta,
        "given": GIVEN,
        "length": LENGTH,
        "temperature": 0.95,
        "pieces": entries,
    }
    (dest / "samples.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--player", choices=tuple(PLAYERS), required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    generate(args.root, args.player, args.threads)
