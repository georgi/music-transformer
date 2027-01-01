"""Trace returning upper-line attacks to the actual sampled score instructions.

Work only from an already scored prompt panel. Count overlapping matches once
per attack, distinguishing a direct request for a prompt part from an alias
through a generated part. A written line may still be copied by attention.
"""

import argparse
import json
from collections import Counter
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np

from experiments.colab import sha
from experiments.compare import read, write
from experiments.listen_blind import load, parts
from experiments.motif import Timeline, windows
from experiments.prompt_memory import HORIZON, PROMPT
from src import score_codec as sc

TYPES = ("written", "later", "indirect", "short", "direct")


def origins(raw):
    """Non-drum destination (zero-based bar, GM program) to instruction type."""
    roots, kinds = {}, {}
    bar = 0
    for i, row in enumerate(raw):
        if row[sc.KIND] == sc.BAR:
            bar += 1
        if row[sc.KIND] != sc.TRACK or row[sc.A] == sc.DRUM:
            continue
        program = int(row[sc.A]) - 2
        lag = int(row[sc.B]) - sc.NEW
        key = bar - 1, program
        if key in roots or row[sc.MEASURE] != bar or bar < 1:
            raise ValueError("Invalid instrument or bar order")
        if lag == 0:
            if row[sc.LINK]:
                raise ValueError("A written part cannot carry a reference")
            roots[key] = i
            kinds[key] = "written"
            continue
        root = roots.get((bar - 1 - lag, program))
        if lag < 1 or root is None or row[sc.LINK] != root:
            raise ValueError("Invalid reference chain")
        roots[key] = root
        if raw[root, sc.MEASURE] > PROMPT:
            kinds[key] = "later"
        elif bar - lag > PROMPT:
            kinds[key] = "indirect"
        else:
            kinds[key] = "direct" if lag >= 8 else "short"
    return kinds


def trace(lines, width, kinds, reference):
    """Reconstruct the original endpoint and attach a label to each attack."""
    recent = {}
    covered = {}
    any_written = entirely_written = entirely_replayed = False
    for tick, group in groupby(sorted(windows(lines, width)), key=itemgetter(0)):
        current = {}
        for _, b, p, i, _, end, pattern in group:
            current[pattern] = b, lines[p][i + width - 1][1], end
            if b < PROMPT or pattern not in recent:
                continue
            start, last, stop = recent[pattern]
            if last >= PROMPT or b - start < 8 or tick - stop < 32:
                continue
            keys = [(p, j) for j in range(i, i + width)]
            labels = [kinds[(lines[p][j][1], p)] for _, j in keys]
            covered.update(zip(keys, labels, strict=True))
            any_written |= "written" in labels
            entirely_written |= all(v == "written" for v in labels)
            entirely_replayed |= all(
                v in ("direct", "short", "indirect") for v in labels
            )
        recent.update(current)
    if bool(covered) != reference["prompt"] or len(covered) != round(
        (reference["prompt_share"] or 0) * reference["attacks"]
    ):
        raise ValueError("Prompt return coverage changed")
    counts = Counter(covered.values())
    return {
        "attacks": len(covered),
        "any_written": any_written,
        "entirely_written": entirely_written,
        "entirely_replayed": entirely_replayed,
        **{k: counts[k] for k in TYPES},
    }


def analyze(data, vocab):
    codec, timeline = sc.ScoreCodec(vocab), Timeline(vocab)
    results = {}
    for name, songs in data["songs"].items():
        recorded = name == "recorded"
        folder = Path(data["control"] if recorded else name)
        if sha(folder / "result.json") != data["sources"][str(folder)]:
            raise ValueError("The continuation files changed")
        selected = {}
        for sid in data["paired"]:
            if not songs[sid]["prompt"]:
                continue
            raw = load(folder, sid)[0 if recorded else 1]
            decoded, _ = parts(raw, codec)
            lines, n = timeline.lines(decoded, PROMPT + HORIZON)
            if n != PROMPT + HORIZON:
                raise ValueError("Incomplete continuation")
            selected[sid] = trace(lines, data["width"], origins(raw), songs[sid])
        keys = (
            "attacks",
            "any_written",
            "entirely_written",
            "entirely_replayed",
            *TYPES,
        )
        counts = {k: sum(song[k] for song in selected.values()) for k in keys}
        results[name] = {"songs": selected, "returns": len(selected), "summary": counts}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    args = p.parse_args()
    panel = read(args.panel)
    with np.load(args.cache, allow_pickle=False) as d:
        results = analyze(panel, json.loads(str(d["vocab"])))
    write(args.out, {"version": 1, "panel": sha(args.panel), "results": results})
    for name, report in results.items():
        print(name, report["returns"], report["summary"])
