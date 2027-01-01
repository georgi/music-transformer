"""Verify the attack-pattern choice and measure its use in recordings or samples."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.compare import read, write
from experiments.score_panel import verify
from experiments.variation import describe
from src import score_codec as sc
from src import score_reprise as rp
from src.music_corpus import LAKH_SHA, tokenizer


def audit_window(codec, raw):
    """Compare the training implementation to sequential replay and musical matches."""
    marked = rp.annotate(raw)
    if not np.array_equal(marked[:, :3], raw[:, :3]) or not np.array_equal(
        marked[:, 4:], raw[:, 4:]
    ):
        raise ValueError("An existing token changed")
    if not np.array_equal(codec.decode(marked), codec.decode(raw)):
        raise ValueError("The score changed")
    verify(marked, codec)
    y = torch.tensor(marked[None, 1:], dtype=torch.long)
    writing, done, source = rp.instructions(y)
    if not torch.equal(source[writing], y[writing][:, :3]):
        raise ValueError("Attack labels were not recoverable from the past")
    info = stats(marked, canonical=True)
    if info["marked"] != int(done.sum()) or info["marked_notes"] != int(writing.sum()):
        raise ValueError("Inconsistent expressive repeat counts")
    return marked, info


def stats(raw, canonical=False):
    kind, pg = raw[:, sc.KIND], raw[:, sc.A]
    headers = raw[(kind == sc.TRACK) & (pg != sc.DRUM)]
    if kind[-1] not in (sc.EOS, sc.MORE):
        complete = int((kind == sc.BAR).sum()) - 1
        headers = headers[headers[:, sc.MEASURE] <= complete]
    result = Counter()
    for row, item in zip(headers, describe(raw), strict=True):
        lag = int(row[sc.VELOCITY]) - sc.NEW
        notes = item["notes"]
        voiced = item["kind"] == "articulation"
        result.update(parts=1, notes=notes)
        if item["rich"]:
            result.update(rich_notes=notes)
        if voiced:
            result.update(variations=1, variation_notes=notes)
            if item["rich"]:
                result.update(rich_variation_notes=notes)
            if item["lag"] >= 8:
                result.update(distant_variation_notes=notes)
        if canonical and ((lag > 0) != voiced or (voiced and item["lag"] != lag)):
            raise ValueError("Marker disagrees with independent recent pattern match")
        if lag > 0:
            if item["kind"] not in ("rewritten", "articulation"):
                raise ValueError("An attempted reprise changed a pitch or position")
            result.update(marked=1, marked_notes=notes)
            if voiced:
                result.update(marked_variation_notes=notes)
            if lag >= 8:
                result.update(marked_distant_notes=notes)
    return result


def audit(cache, split, context=8192):
    codec = rp.RepriseCodec(tokenizer().vocab)
    if split not in ("train", "validation"):
        raise ValueError("Use training or validation music")
    with np.load(cache, allow_pickle=False) as data:
        if (
            str(data["source"]) != LAKH_SHA
            or json.loads(str(data["vocab"])) != codec.vocab
        ):
            raise ValueError("Unexpected corpus")
        digest = str(data["source_sha256"])
        songs = np.split(data[split], data[split + "_lengths"].cumsum()[:-1])
    normal = sc.ScoreCodec(codec.vocab)
    sha = hashlib.sha256()
    totals = Counter()
    for i, song in enumerate(songs):
        if i % 500 == 0:
            print(i, totals["marked"], totals["marked_notes"], flush=True)
        for raw in normal.windows(song, context):
            notes = int(raw[:, sc.COUNT].sum())
            if not notes:
                continue
            marked, info = audit_window(codec, raw)
            sha.update(marked.astype("<i2", copy=False).tobytes())
            totals.update(info)
            totals.update(windows=1, sounding_notes=notes, targets=len(raw) - 1)
    return {
        "version": rp.VERSION,
        "corpus": digest,
        "split": split,
        "context": context,
        "songs": len(songs),
        "sha256": sha.hexdigest(),
        "totals": totals,
    }


def panel(folder):
    data = read(folder / "panel.json")
    songs = {}
    totals = Counter()
    for seed in data["seeds"]:
        with np.load(folder / f"sample-{seed}.score.npz", allow_pickle=False) as f:
            songs[seed] = stats(f["score"])
            totals.update(songs[seed])
    return {"panel": data, "songs": songs, "totals": totals}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", choices=("validation", "train"))
    source.add_argument("--panel", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = panel(args.panel) if args.panel else audit(args.cache, args.split)
    write(args.out, result)
    print(result["totals"])


if __name__ == "__main__":
    main()
