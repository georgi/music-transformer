"""Separate sampled references from music rewritten one note at a time.

Compare each pitched part to the preceding 128 bars of that instrument
in the same meter. Classify the closest *kind* of match, preferring exact
notes, then the same attacks, then transposed attacks, then the onset
multiset. Count the played notes even when emitted with one reference.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from src import score_codec as sc

CLASSES = ("reference", "rewritten", "articulation", "transpose", "rhythm", "fresh")


def describe(raw):
    """Return one record per complete, nonempty pitched part."""
    events = raw[:, sc.KIND]
    met = raw[events == sc.BAR, sc.A]
    n = len(met) - int(events[-1] not in (sc.EOS, sc.MORE))
    headers = np.flatnonzero(events != sc.NOTE)
    roots = {}
    recent = {}
    names = CLASSES[1:-1]
    for j, k in zip(headers[:-1].tolist(), headers[1:].tolist(), strict=True):
        if events[j] != sc.TRACK:
            continue
        pg, bar, root = map(int, raw[j, [sc.A, sc.MEASURE, sc.LINK]])
        if pg == sc.DRUM or bar > n:
            continue
        if root:
            size, keys, rich = roots[root]
            if size != raw[j, sc.COUNT] or k != j + 1:
                raise ValueError("Reference and source size disagree")
        else:
            size = k - j - 1
            if size <= 0:
                raise ValueError("Empty part in complete bar")
            notes = raw[j + 1 : k, sc.A : sc.DURATION + 1]
            shifted = notes[:, :2].copy()
            shifted[:, 1] -= int(shifted[0, 1])
            keys = (
                notes.tobytes(),
                notes[:, :2].tobytes(),
                shifted.tobytes(),
                notes[:, 0].tobytes(),
            )
            rich = (
                size >= 4
                and len(set(notes[:, 0].tolist())) >= 4
                and bool(shifted[:, 1].any())
            )
            roots[j] = size, keys, rich
        lookup = recent.setdefault((pg, int(met[bar - 1])), {})
        kind, lag = "fresh", 0
        for name, value in zip(names, keys, strict=True):
            key = name, value
            prior = lookup.get(key)
            if kind == "fresh" and prior is not None and bar - prior <= sc.MAX_LAG:
                kind, lag = name, bar - prior
            lookup[key] = bar
        if root:
            if kind != "rewritten":
                raise ValueError("Referenced notes have no exact earlier match")
            kind = "reference"
            lag = int(raw[j, sc.B]) - sc.NEW
        yield {
            "bar": bar,
            "program": pg - 2,
            "notes": size,
            "kind": kind,
            "lag": lag,
            "rich": rich,
        }


def count(windows):
    stats = {k: Counter() for k in ("parts", "notes", "rich", "distant")}
    for raw in windows:
        for c in describe(raw):
            name, size = c["kind"], c["notes"]
            stats["parts"][name] += 1
            stats["notes"][name] += size
            if c["rich"]:
                stats["rich"][name] += size
            if c["lag"] >= 8:
                stats["distant"][name] += size
    return stats


def aggregate(records):
    result = {}
    for field in ("parts", "notes", "rich", "distant"):
        total = Counter()
        for song in records.values():
            total.update(song[field])
        n = sum(total.values())
        result[field] = {
            "n": n,
            **{key: total[key] / n if n else None for key in CLASSES},
        }
    return result


def save(path, songs):
    summary = aggregate(songs)
    write(path, {"summary": summary, "songs": songs})
    for key in ("notes", "rich"):
        d = summary[key]
        print(
            path,
            key,
            d["n"],
            *(round(d[k] * 100, 2) if d[k] is not None else "–" for k in CLASSES),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="*", type=Path)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--reference", type=Path)
    p.add_argument("--split", choices=("validation", "train"), default="validation")
    args = p.parse_args()
    print(*CLASSES)
    for folder in args.folders:
        records = {}
        for seed in read(folder / "panel.json")["seeds"]:
            with np.load(
                folder / f"sample-{seed}.score.npz", allow_pickle=False
            ) as data:
                records[seed] = count([data["score"]])
        save(folder / "variation.json", records)
    if args.reference:
        with np.load(args.cache, allow_pickle=False) as data:
            codec = sc.ScoreCodec(json.loads(str(data["vocab"])))
            songs = np.split(
                data[args.split], data[args.split + "_lengths"].cumsum()[:-1]
            )
        records = {}
        for i, song in enumerate(songs):
            records[i] = count(codec.windows(song))
            if (i + 1) % 500 == 0:
                print(i + 1, len(songs), flush=True)
        save(args.reference, records)


if __name__ == "__main__":
    main()
