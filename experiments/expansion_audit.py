"""Audit every changed training window without retaining a second in-memory corpus."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.compare import write
from experiments.score_panel import verify
from src import score_codec as sc
from src import score_expansion as ex
from src.music_corpus import LAKH_SHA, tokenizer


def check(codec, raw, alt):
    """Verify causal side fields, sounding music, supervised labels and weight."""
    data = alt[:, : sc.COLUMNS]
    verify(data, codec)
    if not np.array_equal(codec.decode(raw), codec.decode(data)):
        raise ValueError("A training rewrite changed the music")
    labels = ex.targets(torch.from_numpy(alt)[None])[0].numpy()
    scored = labels[labels[:, sc.KIND] != sc.PAD]
    if not np.array_equal(scored[:, :5], raw[1:, :5]):
        raise ValueError("A rewrite changed a supervision target")
    if raw[:, sc.COUNT].sum() != data[:, sc.COUNT].sum():
        raise ValueError("A rewrite changed the loss denominator")


def audit(cache, context=8192, seed=37):
    codec = sc.ScoreCodec(tokenizer().vocab)
    with np.load(cache, allow_pickle=False) as data:
        if (
            str(data["source"]) != LAKH_SHA
            or json.loads(str(data["vocab"])) != codec.vocab
        ):
            raise ValueError("Unexpected corpus")
        digest = str(data["source_sha256"])
        songs = np.split(data["train"], data["train_lengths"].cumsum()[:-1])
    sha = hashlib.sha256()
    totals = Counter()
    for i, song in enumerate(songs):
        if i % 500 == 0:
            print(i, totals["variants"], flush=True)
        for raw in codec.windows(song, context):
            notes = int(raw[:, sc.COUNT].sum())
            if not notes:
                continue
            idx = totals["windows"]
            totals.update(windows=1, notes=notes, targets=len(raw) - 1)
            alt, trace = ex.variant(raw, context, seed + idx)
            totals.update(trace)
            if alt is None:
                continue
            check(codec, raw, alt)
            totals.update(
                variants=1, verified_notes=notes, verified_targets=len(raw) - 1
            )
            sha.update(idx.to_bytes(8, "little"))
            sha.update(alt.astype("<i2", copy=False).tobytes())
    return {
        "version": ex.VERSION,
        "corpus": digest,
        "split": "train",
        "context": context,
        "seed": seed,
        "songs": len(songs),
        "variants_sha256": sha.hexdigest(),
        **totals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument("--out", type=Path, default=root / "expansion-audit.json")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = audit(args.cache, args.context, args.seed)
    write(args.out, result)
    print(result)


if __name__ == "__main__":
    main()
