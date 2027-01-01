"""Separate starts of reference chains from sustained reuse in a score.

Count one opportunity each time a program starts a part after playing in
the previous bar of the same meter. A streak counts consecutive earlier bars
in which this instrument referred to any of its own past parts. Re-entering
after a gap and changes in meter reset the streak. No empty bar or missing
instrument is treated as a fresh part.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from src import score_codec as sc

BUCKETS = ("0", "1", "2–3", "4–7", "8+")


def bucket(streak):
    return min(len(BUCKETS) - 1, streak.bit_length())


def summarize(raw):
    """Return additive counts. Keep percussion and pitched parts separate."""
    results = [Counter(), Counter()]
    seen, histories = {}, {}
    idx = np.flatnonzero(raw[:, sc.KIND] == sc.TRACK)
    bars = raw[raw[:, sc.KIND] == sc.BAR, sc.A]
    ends = np.flatnonzero(raw[:, sc.KIND] != sc.NOTE)
    stop = np.r_[ends[1:], len(raw)]
    sizes = dict(zip(ends.tolist(), (stop - ends - 1).tolist()))
    for i, measure, pg, ref, copies in zip(
        idx.tolist(),
        raw[idx, sc.MEASURE].tolist(),
        raw[idx, sc.PROGRAM].tolist(),
        raw[idx, sc.B].tolist(),
        raw[idx, sc.COUNT].tolist(),
    ):
        kind = int(pg == sc.DRUM)
        c = results[kind]
        lag = ref - sc.NEW
        n = sizes[i] + copies
        key = (pg, int(bars[measure - 1]))
        last, run = seen.get(key, (-999, 0))
        c["parts"] += 1
        c["notes"] += n
        if measure - last == 1:
            b = BUCKETS[bucket(run)]
            c["after_" + b] += 1
            if lag:
                c["reuse_" + b] += 1
                if lag >= 8:
                    c["distant_" + b] += 1
        elif measure - last <= sc.MAX_LAG:
            run = 0
            c["after_gap"] += 1
            c["reuse_gap"] += int(bool(lag))
        else:
            run = 0
            if lag:
                raise ValueError("Reference before the instrument has played")
        if lag:
            c["copies"] += 1
            c["copied_notes"] += n
            if lag >= 8:
                c["distant_parts"] += 1
                c["distant_notes"] += n
            root = int(raw[i, sc.LINK])
            if not (0 < root < i and sizes.get(root) == copies):
                raise ValueError("Invalid source part")
        else:
            root = i
        # A freshly written set of notes can reproduce an earlier part
        # without an explicit reference. Count this as a separate outcome.
        body = raw[root + 1 : root + 1 + sizes[root], 1:5].tobytes()
        old = histories.get((key, body), -999)
        if not lag and measure - old <= sc.MAX_LAG and n:
            c["implicit_notes"] += n
        histories[key, body] = measure
        seen[key] = (measure, run + 1 if lag else 0)
    return {"pitched": results[0], "drums": results[1]}


def combine(records):
    totals = {"pitched": Counter(), "drums": Counter()}
    for record in records:
        for k, counter in totals.items():
            counter.update(record[k])
    return totals


def rates(c):
    def div(x, y):
        return c[x] / c[y] if c[y] else None

    return {
        "part_reuse": div("copies", "parts"),
        "note_reuse": div("copied_notes", "notes"),
        "implicit": div("implicit_notes", "notes"),
        "distant": div("distant_notes", "notes"),
        "chain": {
            b: {
                "n": c["after_" + b],
                "p": div("reuse_" + b, "after_" + b),
                "distant": div("distant_" + b, "after_" + b),
            }
            for b in (*BUCKETS, "gap")
        },
    }


def panel(songs):
    songs = dict(songs)
    if not songs:
        raise ValueError("Empty evaluation panel")
    totals = combine(songs.values())
    return {
        "songs": songs,
        "totals": totals,
        "stats": {k: rates(v) for k, v in totals.items()},
    }


def reference(cache):
    with np.load(cache, allow_pickle=False) as d:
        codec = sc.ScoreCodec(json.loads(str(d["vocab"])))
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    for i, song in enumerate(songs):
        yield i, combine(summarize(x) for x in codec.windows(song))


def generated(folder):
    for seed in read(folder / "panel.json")["seeds"]:
        with np.load(folder / f"sample-{seed}.score.npz", allow_pickle=False) as d:
            raw = d["score"]
        yield seed, summarize(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    def save(path, records):
        data = panel(records)
        write(path, data)
        row = data["stats"]["pitched"]
        values = [row[k] for k in ("note_reuse", "implicit", "distant")]
        values.extend(v["p"] for v in row["chain"].values())
        print(path, *("–" if v is None else f"{100 * v:.1f}" for v in values))

    if args.reference:
        save(args.reference, reference(args.cache))
    for folder in args.folders:
        save(folder / "feedback.json", generated(folder))


if __name__ == "__main__":
    main()
