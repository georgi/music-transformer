"""Find a pitched line that goes away and comes back, with or without edits.

This listening aid uses the existing A B A' form test first. Within a pair
of four-bar passages require a rich upper line on one program that subsides
in the intervening music. It may be accompaniment. Calling it the melody
would require an additional annotation.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.compare import write
from experiments.cues import bar_sets
from experiments.form import triples
from experiments.line_overlap import panel
from experiments.motif import Timeline

VERSION = 1


def match(before, gap, after):
    """Compare upper pitches indexed by (relative bar, physical tick)."""
    same = {k for k in before.keys() & after.keys() if before[k] == after[k]}
    if (
        len(same) < 8
        or len({b for b, t in same}) < 3
        or len({before[k] % 12 for k in same}) < 4
        or len(same) < 0.65 * (len(before) + len(after) - len(same))
    ):
        return None
    overlap = max(
        sum(gap.get(((b + shift) % 4, t)) == before[b, t] for b, t in same)
        for shift in range(4)
    )
    if 4 * overlap > len(same):
        return None
    substitutions = sorted(
        [b + 1, t, before[b, t], after[b, t]]
        for b, t in before.keys() & after.keys() - same
    )
    return {
        "common": len(same),
        "gap": overlap,
        "before": len(before),
        "after": len(after),
        "identical": before == after,
        "substitutions": substitutions,
    }


def describe(grid, rows, *, from_cache=False):
    lines, n = grid.lines(rows, from_cache=from_cache)
    complete = from_cache or bool(len(rows) and rows[-1, 0] == grid.vocab["EOS_None"])
    result = {"bars": n, "complete": complete, "first": None, "changed": None}
    if not lines or n < 12:
        return result
    seq = [
        {(t, int(grid.program[p]), int(grid.pitch[q])) for t, p, q in bar}
        for bar in bar_sets(rows, grid.vocab, n)
    ]
    bars = np.flatnonzero(rows[:, 0] == grid.bar)[:n]
    meter = rows[bars + 1, 0]
    edges = [0, *grid.ticks[meter].cumsum().tolist()]
    parts = [{} for _ in range(n)]
    for instrument, line in lines.items():
        for t, b, q in line:
            parts[b].setdefault(instrument, {})[t - edges[b]] = q

    @lru_cache(maxsize=256)
    def phrase(start):
        out = {}
        for i, bar in enumerate(parts[start : start + 4]):
            for pg, notes in bar.items():
                d = out.setdefault(pg, {})
                for tick, pitch in notes.items():
                    d[i, tick] = pitch
        return out

    for a, b, c in triples(seq):
        if not np.array_equal(meter[a : a + 4], meter[c : c + 4]):
            continue
        old, middle, new = (phrase(i) for i in (a, b, c))
        for pg in sorted(old.keys() & new.keys()):
            detail = match(old[pg], middle.get(pg, {}), new[pg])
            if detail is None:
                continue
            item = {
                "bars": [a + 1, b + 1, c + 1],
                "ticks": [[edges[i], edges[i + 4]] for i in (a, b, c)],
                "program": pg,
                **detail,
            }
            if result["first"] is None:
                result["first"] = item
            if detail["substitutions"]:
                result["changed"] = item
                return result
    return result


def counts(pieces, horizon):
    def present(row, k):
        return (
            row["bars"] >= horizon
            and row[k] is not None
            and row[k]["bars"][2] + 3 <= horizon
        )

    return {
        "n": len(pieces),
        "eligible": sum(x["bars"] >= horizon for x in pieces.values()),
        **{
            k: sum(present(x, k) for x in pieces.values()) for k in ("first", "changed")
        },
        "changed_complete": sum(
            x["complete"] and present(x, "changed") for x in pieces.values()
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--reference", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("folders", type=Path, nargs="*")
    args = p.parse_args()
    panels = {}
    with np.load(args.cache, allow_pickle=False) as data:
        grid = Timeline(json.loads(str(data["vocab"])))
        digest = str(data["source_sha256"])
        if args.reference:
            panels["validation"] = enumerate(
                np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
            )
    panels.update({str(f): panel(f) for f in args.folders})
    if not panels:
        p.error("Supply generation folders or --reference")
    results = {}
    for name, items in panels.items():
        songs = {
            str(seed): describe(grid, raw, from_cache=name == "validation")
            for seed, raw in items
        }
        summary = {str(n): counts(songs, n) for n in (32, 64)}
        results[name] = {"songs": songs, "summary": summary}
        print(name, *[list(row.values()) for row in summary.values()], flush=True)
    write(args.out, {"version": VERSION, "corpus": digest, "panels": results})


if __name__ == "__main__":
    main()
