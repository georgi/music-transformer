"""Measure how much of a newly written part its planned source explains.

For each planned return, find the previous part of the same program in
the named bar, resolving references. Count common onsets, common attacks
and exact dynamics and duration. Keep complete explicit references apart.
This estimates the opportunities for a learned copy of individual notes.
"""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from src import outline as ol
from src import score_codec as sc


def parts(raw):
    kind = raw[:, sc.KIND]
    plan = raw[kind == ol.OUTLINE]
    meters = raw[kind == sc.BAR, sc.A]
    end = len(meters) - int(kind[-1] not in (sc.EOS, sc.MORE))
    if end > len(plan):
        raise ValueError("Missing outline")
    stop = np.flatnonzero(kind != sc.NOTE)
    played, bodies = {}, {}
    for header, next_ in zip(stop[:-1].tolist(), stop[1:].tolist(), strict=True):
        if kind[header] != sc.TRACK:
            continue
        pg, bar, link = map(int, raw[header, [sc.A, sc.MEASURE, sc.LINK]])
        if pg == sc.DRUM or bar > end:
            continue
        if link:
            notes = bodies[link]
        else:
            notes = tuple(
                map(tuple, raw[header + 1 : next_, sc.A : sc.DURATION + 1].tolist())
            )
            if not notes:
                raise ValueError("Empty part")
            bodies[header] = notes
        lag = int(plan[bar - 1, sc.A]) - sc.NEW
        key = (pg, int(meters[bar - 1]))
        source = played.get((key, bar - lag))
        if lag > 0 and bar - lag < 1:
            raise ValueError("Invalid lag")
        yield notes, bool(link), lag, source
        played[key, bar] = notes


def count(raw):
    c = Counter()
    for current, reference, lag, source in parts(raw):
        n = len(current)
        c["notes"] += n
        if reference:
            c["references"] += n
            continue
        c["written"] += n
        if source is None:
            continue
        c["available"] += n
        b = "far" if lag >= 8 else "near"
        c[b] += n
        notes = {note[:2]: note[2:] for note in source}
        onset = {k[0] for k in notes}
        if len(notes) != len(source):
            raise ValueError("Duplicate attacks in the source")
        ordered = sorted(notes)
        previous = (0, 0)
        for t, p, v, d in current:
            i = bisect_right(ordered, previous)
            j = bisect_left(ordered, (t, 0), i)
            c[b + "_next"] += int(i < len(ordered) and ordered[i][0] == t)
            c[b + "_first"] += int(j < len(ordered) and ordered[j] == (t, p))
            c[b + "_timing"] += int(t in onset)
            if (t, p) in notes:
                c[b + "_pitch"] += 1
                c[b + "_velocity"] += int(notes[t, p][0] == v)
                c[b + "_duration"] += int(notes[t, p][1] == d)
                c[b + "_exact"] += int(notes[t, p] == (v, d))
            previous = (t, p)
        if {a[:2] for a in source} == {a[:2] for a in current}:
            c[b + "_part"] += n
    return c


def summary(c):
    def ratio(a, b):
        return a / b if b else None

    stats = {
        "notes": c["notes"],
        "written": c["written"],
        "available": ratio(c["available"], c["written"]),
        "matched": ratio(c["near_pitch"] + c["far_pitch"], c["written"]),
    }
    for k in ("near", "far"):
        stats[k] = {
            "n": c[k],
            **{
                m: ratio(c[k + "_" + m], c[k])
                for m in (
                    "timing",
                    "pitch",
                    "exact",
                    "part",
                    "next",
                    "first",
                    "velocity",
                    "duration",
                )
            },
        }
    return stats


def save(path, songs):
    totals = Counter()
    for song in songs.values():
        totals.update(song)
    stats = summary(totals)
    write(path, {"summary": stats, "songs": songs})
    print(path, stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    for d in args.folders:
        songs = {}
        for seed in read(d / "panel.json")["seeds"]:
            with np.load(d / f"sample-{seed}.score.npz", allow_pickle=False) as rec:
                songs[seed] = count(rec["score"])
        save(d / "echo.json", songs)
    if args.reference:
        with np.load(args.cache, allow_pickle=False) as data:
            codec = ol.OutlineCodec(json.loads(str(data["vocab"])))
            examples = np.split(
                data["validation"], data["validation_lengths"].cumsum()[:-1]
            )
        songs = {}
        for i, song in enumerate(examples):
            counts = Counter()
            for raw in codec.windows(song):
                counts.update(count(raw))
            songs[i] = counts
        save(args.reference, songs)


if __name__ == "__main__":
    main()
