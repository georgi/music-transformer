"""Where does a generated plan for a four-bar return break down?

An intended phrase points from at least three out of four measures to
corresponding measures at the same lag of eight or more. We use direct
outline links. The middle must contain four bars with at least three
pitched labels and at most one label descended from either outer group.
Inspect the earliest intended return independently of the played notes.

The realized overlap is the mean pitched onset/instrument/pitch Jaccard
for the four aligned pairs. This measures realization at the planned bars.
It does not replace the stricter contrast check on the actual music.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.cues import bar_sets, overlap
from src import outline as ol
from src import score_codec as sc


def roots(plan):
    parent = []
    for i, row in enumerate(plan):
        lag = int(row[sc.A]) - sc.NEW
        pitched = row[sc.B] != ol.NO_TONE
        if not 0 <= lag <= min(i, sc.MAX_LAG) or (
            lag and (not pitched or parent[i - lag] < 0)
        ):
            raise ValueError("Invalid outline link")
        parent.append(parent[i - lag] if lag else i if pitched else -1)
    return parent


def first(plan):
    """Return zero-based offsets. Never read performance rows to choose a phrase."""
    origin = roots(plan)
    lags = (plan[:, sc.A] - sc.NEW).tolist()
    for c in range(8, len(lags) - 3):
        part = lags[c : c + 4]
        for lag in set(part):
            if lag < 8 or lag > c or part.count(lag) < 3:
                continue
            a = c - lag
            outer = set(origin[a : a + 4] + origin[c : c + 4]) - {-1}
            for b in range(a + 4, c - 3):
                middle = origin[b : b + 4]
                if middle.count(-1) <= 1 and sum(j in outer for j in middle) <= 1:
                    return a, b, c
    return None


def realization(raw, chart, n):
    """Track parts by their source rows, including chains of references."""
    events = raw[:, sc.KIND]
    meters = raw[events == sc.BAR, sc.A]
    parts = [{} for _ in range(n)]
    for j in np.flatnonzero(events == sc.TRACK):
        pg, bar, link = map(int, raw[j, [sc.A, sc.MEASURE, sc.LINK]])
        if bar <= n and pg != sc.DRUM:
            parts[bar - 1][pg] = link or int(j)
    counters = Counter()
    for i, guide in enumerate(chart[:n]):
        lag = int(guide[sc.A]) - sc.NEW
        if lag < 8:
            continue
        if i < lag:
            raise ValueError("Reference before the start of the piece")
        counters["bars"] += 1
        earlier, now = parts[i - lag], parts[i]
        counters["source_parts"] += len(earlier)
        counters["current_parts"] += len(now)
        if meters[i] != meters[i - lag]:
            counters["different_meter"] += 1
            continue
        for pg in earlier.keys() & now.keys():
            counters["present"] += 1
            if earlier[pg] == now[pg]:
                counters["matched"] += 1
            elif raw[now[pg], sc.MEASURE] == i + 1:
                counters["written"] += 1
            else:
                counters["other"] += 1
    return counters


def analyze(raw, codec):
    kind = raw[:, sc.KIND]
    chart = raw[kind == ol.OUTLINE]
    stop = int(kind[-1]) in (sc.EOS, sc.MORE)
    n = max(0, int(np.sum(kind == sc.BAR)) - int(not stop))
    seq = bar_sets(codec.decode(raw, partial=True), codec.vocab, n)
    result = {
        "planned_bars": len(chart),
        "completed": n,
        "distant": realization(raw, chart, n),
    }
    for size in (32, 64):
        triple = first(chart[:size]) if len(chart) >= size else None
        record = {"planned": bool(triple), "played": False, "scored": False}
        if triple:
            a, b, c = triple
            record["bars"] = [a + 1, b + 1, c + 1]
            if n >= c + 4:
                vals = [
                    overlap(seq[i], seq[j])
                    for i, j in zip(range(a, a + 4), range(c, c + 4))
                ]
                value = float(np.mean(vals))
                active = min(sum(map(bool, seq[j : j + 4])) for j in (a, c))
                record.update(
                    played=value >= 0.65 and active >= 3,
                    scored=True,
                    overlaps=vals,
                    mean=value,
                )
        result[str(size)] = record
    return result


def summarize(records):
    out = {}
    counts = Counter()
    for song in records.values():
        counts.update(song.get("distant", {}))
    if counts["source_parts"]:
        out["distant"] = {
            "present": counts["present"] / counts["source_parts"],
            "same": counts["matched"] / max(1, counts["present"]),
            "new": counts["written"] / max(1, counts["present"]),
            "other": counts["other"] / max(1, counts["present"]),
            "counts": dict(counts),
        }
    for size in ("32", "64"):
        items = [row[size] for row in records.values()]
        avg = [r["mean"] for r in items if r["scored"]]
        out[size] = {
            "n": len(items),
            **{k: sum(r[k] for r in items) for k in ("planned", "played", "scored")},
            "overlap": float(np.mean(avg)) if avg else None,
        }
    return out


def evaluate(folder, codec):
    for seed in read(folder / "panel.json")["seeds"]:
        with np.load(folder / f"sample-{seed}.score.npz", allow_pickle=False) as d:
            raw = d["score"]
        if not np.any(raw[:, sc.KIND] == ol.OUTLINE):
            raise ValueError("An outline panel is required")
        yield seed, analyze(raw, codec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    def save(path, records):
        songs = dict(records)
        stats = summarize(songs)
        write(path, {"summary": stats, "songs": songs})
        print(path, stats, flush=True)

    with np.load(args.cache, allow_pickle=False) as data:
        codec = ol.OutlineCodec(json.loads(str(data["vocab"])))
        if args.reference:
            songs = np.split(
                data["validation"], data["validation_lengths"].cumsum()[:-1]
            )
            save(
                args.reference,
                (
                    (i, analyze(next(codec.windows(song)), codec))
                    for i, song in enumerate(songs)
                ),
            )
    for folder in args.folders:
        save(folder / "phrases.json", evaluate(folder, codec))


if __name__ == "__main__":
    main()
