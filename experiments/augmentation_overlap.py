"""Conservative eight-bar exposure audit for augmented pretraining.

Drop instrument names after the ordinary same-instrument attack cleanup.
Require the same multiset of (bar, onset, pitch) under *one* shift for the
whole window, including all doublings. Retain rests and time signatures.
Rebalancing players, changing duration and transferring a phrase cannot
invalidate these keys. A backing rest can, so also scan its alternatives.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from experiments.colab import sha
from experiments.compare import write
from src import score_codec as sc
from src.score_augment import Augment

WIDTH = 8
VERSION = 1


def windows(section, codec, width=WIDTH):
    """Factor each bar into intervals and one absolute pitch anchor.

    Concatenate the relative bar keys, plus their anchors centered on
    one common window pitch. The interval between *different bars*
    therefore survives. Silence has its own out-of-range sentinel.
    """
    bars = section[:, 0] == codec.bar
    mark = np.flatnonzero(bars)
    if len(mark) < width:
        return
    keep = (section[:, 0] == codec.note) & (section[:, 2] != codec.programs[sc.DRUM])
    b = bars.cumsum()[keep] - 1
    pos = codec.position[section[keep, 1]]
    pitches = codec.pitch[section[keep, 3]]
    counts = np.bincount(b, minlength=len(mark))
    lengths = sliding_window_view(counts, width)
    qualified = np.flatnonzero(
        (lengths.sum(1) >= 4 * width) & ((lengths > 0).sum(1) >= 3 * width // 4)
    )
    if not len(qualified):
        return
    anchor = np.zeros(len(mark), dtype=np.int16)
    np.maximum.at(anchor, b, pitches)
    order = np.lexsort((pitches, pos, b))
    notes = np.column_stack((pos, pitches - anchor[b]))[order].astype(np.int8).tobytes()
    offset = 0
    hashes = bytearray()
    for start, n in zip(mark.tolist(), counts.tolist(), strict=True):
        stop = offset + 2 * n
        meter = int(section[start + 1, 0]).to_bytes(2, "little")
        hashes.extend(
            hashlib.blake2b(meter + notes[offset:stop], digest_size=16).digest()
        )
        offset = stop
    group = sliding_window_view(anchor, width)
    peak = group.max(1)
    centered = np.where(group > 0, group - peak[:, None], -128).astype(np.int8)
    for start in qualified.tolist():
        yield (
            start,
            bytes(hashes[start * 16 : (start + width) * 16])
            + centered[start].tobytes(),
            int(peak[start]),
        )


def query(songs, codec, ids):
    lookup = defaultdict(list)
    counts = {}
    for i, song in zip(ids, songs, strict=True):
        counts[i] = 0
        for start, key, pitch in windows(codec.prepare(song), codec):
            lookup[key].append((i, start, pitch))
            counts[i] += 1
    return lookup, counts


def audit(cache, split="validation", seeds=(37,), context=8192, allow_test=False):
    if split != "validation" and not (split == "test" and allow_test):
        raise ValueError("Use validation until the final selection is frozen")
    with np.load(cache, allow_pickle=False) as data:
        codec = sc.ScoreCodec(json.loads(str(data["vocab"])))
        val = np.split(data[split], data[split + "_lengths"].cumsum()[:-1])
        train = np.split(data["train"], data["train_lengths"].cumsum()[:-1])
        cfg = json.loads(str(data["study"])) if "study" in data.files else {}
        source = str(data["source_sha256"])
    ids = cfg.get("song_ids", {})
    lookup, counts = query(val, codec, ids.get(split, range(len(val))))
    training_ids = ids.get("train", range(len(train)))
    hits = {}
    thin = Augment(codec, ["thin"])
    both = Augment(codec, ["answers", "thin"])
    idx = 0

    def scan(x, kind, train_id, base, seed):
        for start, key, pitch in windows(x, codec):
            for i, pos, old in lookup.get(key, ()):
                distance = old - pitch
                name = (i, pos)
                trace = {
                    "song": i,
                    "bar": pos + 1,
                    "train_song": train_id,
                    "train_bar": base + start + 1,
                    "semitones": distance,
                    "variant": kind,
                    "seed": seed,
                }
                if name not in hits or abs(distance) < abs(hits[name]["semitones"]):
                    hits[name] = trace

    for j, song in enumerate(train):
        # Include every original window, even ones crossing a context split.
        scan(codec.prepare(song), "recorded", training_ids[j], 0, None)
        base = 0
        for raw, section in codec.sections(song, context):
            if raw[:, sc.COUNT].sum():
                for seed in seeds:
                    plain, t = thin.edit(section, seed + idx)
                    if "thin" in t:
                        scan(plain, "thin", training_ids[j], base, seed)
                    edited, trace = both.edit(section, seed + idx)
                    if "thin" in trace and trace.get("thin") != t.get("thin"):
                        scan(edited, "mixed", training_ids[j], base, seed)
                idx += 1
            base += int(raw[1, sc.A])
        if (j + 1) % 500 == 0:
            print(j + 1, idx, len(hits), flush=True)
    records = [hits[k] for k in sorted(hits)]
    return {
        "version": VERSION,
        "corpus": source,
        "archive": sha(cache),
        "seeds": list(seeds),
        "split": split,
        "context": context,
        "train_windows": idx,
        "eligible_windows": sum(counts.values()),
        "songs": len(counts),
        "potential_songs": sorted({h["song"] for h in records}),
        "within_five": sorted({h["song"] for h in records if abs(h["semitones"]) <= 5}),
        "matches": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[37])
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    result = audit(
        args.cache,
        "test" if args.final_test else "validation",
        seeds=args.seeds,
        allow_test=args.final_test,
    )
    write(args.out, result)
    print(
        result["eligible_windows"],
        len(result["matches"]),
        result["potential_songs"],
        flush=True,
    )


if __name__ == "__main__":
    main()
