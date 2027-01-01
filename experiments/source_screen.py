"""Fingerprint the original collection as a single exclusion set.

No partition membership, examples or model scores leave this operation.
The same filter applies to every original song, including the reserved ones.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from experiments.extra_midi import KEY_BYTES, fingerprints, score_codec, sha
from src import compound_codec as cc
from src import score_supplement as extra
from src.music_corpus import LAKH_SHA

VERSION = 1
WIDTH = 32
SPAN = 16
SPLITS = ("train", "validation", "test")


def lines(rows, codec):
    """Top pitch per attack per player, independent of tempo or instrument ID."""
    m = (rows[:, 0] == codec.note) & (rows[:, 2] != codec.programs[1])
    if m.sum() < WIDTH:
        return
    bar = (rows[:, 0] == codec.bar).cumsum()[m]
    tick = bar * 64 + codec.position[rows[m, 1]]
    pg = codec.program[rows[m, 2]]
    pitch = codec.pitch[rows[m, 3]]
    order = np.lexsort((pitch, tick, pg))
    idx = order[
        np.r_[np.diff(pg[order]) != 0, False] | np.r_[np.diff(tick[order]) != 0, True]
    ]
    for line in np.split(pitch[idx], np.flatnonzero(np.diff(pg[idx])) + 1):
        if len(line) >= WIDTH:
            yield line


def melody_keys(rows, codec):
    """Winnow transposition-invariant 32-attack windows, ignoring rhythm.

    Using the local minimum in runs of 16 windows lets a shifted introduction
    match without storing every overlapping phrase. Ignore repeated tones,
    simple scales and patterns with few distinct pitches or intervals.
    """
    powers = np.power(np.uint64(257), np.arange(WIDTH - 1, dtype=np.uint64))
    keys = set()
    for line in lines(rows, codec):
        intervals = np.diff(line).astype(np.int16)
        codes = (intervals.astype(np.int64) + 128).astype(np.uint64)
        ranking = np.convolve(codes, powers, mode="valid")
        # Mix the low-entropy high bits before comparing neighboring hashes.
        ranking ^= ranking >> np.uint64(25)
        ranking *= np.uint64(0x9E3779B97F4A7C15)
        view = sliding_window_view(ranking, min(len(ranking), SPAN))
        idx = np.unique(view.argmin(1) + np.arange(len(view)))
        seq = sliding_window_view(line, WIDTH)[idx]
        diff = np.diff(seq, axis=1)
        varied = (
            (np.count_nonzero(diff, axis=1) >= 20)
            & (np.count_nonzero(np.diff(np.sort(seq, axis=1), axis=1), axis=1) >= 6)
            & (np.count_nonzero(np.diff(np.sort(diff, axis=1), axis=1), axis=1) >= 5)
        )
        for phrase in diff[varied].astype(np.int8):
            keys.add(hashlib.blake2b(phrase.tobytes(), digest_size=KEY_BYTES).digest())
    return keys


def create(base, manifest, dest):
    codec = score_codec()
    records = json.loads(manifest.read_text())
    remaining = {r["digest"] for r in records}
    if len(remaining) != len(records):
        raise ValueError("Duplicate original manifest IDs")
    keys, melody = bytearray(), bytearray()
    songs = 0
    first = sha(base)
    with np.load(base, allow_pickle=False) as d:
        if str(d["source"]) != LAKH_SHA or json.loads(str(d["vocab"])) != codec.vocab:
            raise ValueError("Use the original REMI archive and its vocabulary")
        for split in SPLITS:
            for ids in extra.flat_songs(base, d[split + "_lengths"], split):
                digest = hashlib.sha256(ids.tobytes()).hexdigest()
                if digest not in remaining:
                    raise ValueError("Manifest does not describe this base")
                remaining.remove(digest)
                rows = codec.prepare(cc.encode(ids, codec.vocab))
                keys.extend(fingerprints(rows, codec))
                melody.extend(b"".join(sorted(melody_keys(rows, codec))))
                songs += 1
                if songs % 2000 == 0:
                    print("Screened", songs, flush=True)
    if remaining or sha(base) != first:
        raise ValueError("Incomplete or changed base")
    payload = {
        "version": VERSION,
        "base": first,
        "manifest": sha(manifest),
        "songs": songs,
        "code": sha(Path(__file__)),
        "encoder": sha(Path("experiments/extra_midi.py")),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        metadata=json.dumps(payload),
        phrases=np.unique(np.frombuffer(keys, dtype=f"V{KEY_BYTES}")),
        melodies=np.unique(np.frombuffer(melody, dtype=f"V{KEY_BYTES}")),
    )
    tmp.replace(dest)
    print(
        "Protected",
        songs,
        "originals",
        len(keys) // KEY_BYTES,
        len(melody) // KEY_BYTES,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("data/lakh.npz"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p.add_argument("--dest", type=Path, default=Path("data/sources/exclusions.npz"))
    args = p.parse_args()
    create(args.base, args.manifest, args.dest)
