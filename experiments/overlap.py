"""Look for exact pitched four- and eight-bar excerpts in the training corpus.

A match requires the same meter, onset, program and pitch throughout. Velocity,
duration and percussion are ignored. This is a conservative exposure check,
insensitive to many forms of resemblance, including transposed melodies.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.compound_codec import model_rows
from src.event_data import normalize

SIZE = 16
WIDTHS = (4, 8)
VERSION = 1


def fingerprints(rows, vocab):
    """Emit short fixed-size keys, one per bar, including silent bars."""
    x = normalize(rows[model_rows(rows, vocab)], vocab, "ordered")
    starts = np.flatnonzero(x[:, 0] == vocab["Bar_None"])
    pitched = (x[:, 0] == vocab["MASK_None"]) & (x[:, 2] != vocab["Program_-1"])
    counts = np.bincount(
        (x[:, 0] == vocab["Bar_None"]).cumsum()[pitched] - 1, minlength=len(starts)
    )
    notes = x[pitched, 1:4].astype("<i2", copy=False).tobytes()
    offset = 0
    hashes = bytearray()
    for pos, n in zip(starts.tolist(), counts.tolist()):
        stop = offset + 6 * n
        meter = int(x[pos + 1, 0]) if pos + 1 < len(x) else 0
        data = meter.to_bytes(2, "little") + notes[offset:stop]
        hashes.extend(hashlib.blake2b(data, digest_size=SIZE).digest())
        offset = stop
    return bytes(hashes), counts


def training_index(cache, index):
    with np.load(cache, allow_pickle=False) as d:
        digest = str(d["source_sha256"])
        vocab = json.loads(str(d["vocab"]))
        if index.exists():
            with np.load(index, allow_pickle=False) as saved:
                if int(saved["version"]) != VERSION or str(saved["source"]) != digest:
                    raise ValueError("Fingerprint cache mismatch")
                return saved["hashes"].tobytes(), saved["bars"].tolist(), vocab
        songs = np.split(d["train"], d["train_lengths"].cumsum()[:-1])
    raw = bytearray()
    lengths = []
    for i, song in enumerate(songs):
        keys, _ = fingerprints(song, vocab)
        raw.extend(keys)
        lengths.append(len(keys) // SIZE)
        if (i + 1) % 3000 == 0:
            print("Indexed", i + 1, flush=True)
    index.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        index,
        version=VERSION,
        source=digest,
        hashes=np.frombuffer(raw, dtype=np.uint8),
        bars=lengths,
    )
    return bytes(raw), lengths, vocab


def query(source, vocab, width):
    by_song = {}
    for name, x in source:
        raw, counts = fingerprints(x, vocab)
        windows = []
        for i in range(len(counts) - width + 1):
            playing = counts[i : i + width]
            if (
                int(playing.sum()) < 4 * width
                or int(np.count_nonzero(playing)) < 3 * width // 4
            ):
                continue
            windows.append((i, raw[i * SIZE : (i + width) * SIZE]))
        by_song[name] = windows
    return by_song


def compare(train, lengths, panels, width):
    keys = {
        item: None
        for panel in panels.values()
        for song in panel.values()
        for _, item in song
    }
    offset = 0
    for song_id, count in enumerate(lengths):
        for j in range(count - width + 1):
            pos = (offset + j) * SIZE
            item = train[pos : pos + width * SIZE]
            if item in keys and keys[item] is None:
                keys[item] = [song_id, j + 1]
        offset += count
    if offset * SIZE != len(train):
        raise ValueError("Invalid training index boundaries")
    output = {}
    for name, songs in panels.items():
        matches = {}
        for seed, windows in songs.items():
            hits = [
                [start + 1, *keys[item]]
                for start, item in windows
                if keys[item] is not None
            ]
            matches[seed] = {"eligible": len(windows), "matches": hits}
        eligible = sum(d["eligible"] for d in matches.values())
        n = sum(len(d["matches"]) for d in matches.values())
        output[name] = {
            "songs": len(songs),
            "eligible_songs": sum(bool(v["eligible"]) for v in matches.values()),
            "matching_songs": sum(bool(v["matches"]) for v in matches.values()),
            "eligible_windows": eligible,
            "matches": n,
            "fraction": n / eligible if eligible else None,
            "records": matches,
        }
    return output


def generated(folder, vocab):
    for seed in json.loads((folder / "panel.json").read_text())["seeds"]:
        with np.load(folder / f"sample-{seed}.npz", allow_pickle=False) as d:
            rows = d["rows"]
        if len(rows) and rows[-1, 0] != vocab["EOS_None"]:
            # The last bar may have been truncated at the event budget.
            bars = np.flatnonzero(rows[:, 0] == vocab["Bar_None"])
            rows = rows[: bars[-1]] if len(bars) else rows[:0]
        yield seed, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument(
        "--index", type=Path, default=Path("data/research/train-fingerprints.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    train, lengths, vocab = training_index(args.cache, args.index)
    paths = {folder: folder / "overlap.json" for folder in args.folders}
    if args.reference:
        paths["validation"] = args.reference
        with np.load(args.cache, allow_pickle=False) as d:
            songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    reports = {name: {} for name in paths}
    for width in WIDTHS:
        panels = {
            name: query(
                enumerate(songs) if name == "validation" else generated(name, vocab),
                vocab,
                width,
            )
            for name in paths
        }
        for name, result in compare(train, lengths, panels, width).items():
            reports[name][str(width)] = result
            print(
                name,
                width,
                result["matching_songs"],
                "/",
                result["eligible_songs"],
                "songs,",
                result["matches"],
                "/",
                result["eligible_windows"],
                "windows",
                flush=True,
            )
    for name, path in paths.items():
        path.write_text(json.dumps(reports[name], allow_nan=False))


if __name__ == "__main__":
    main()
