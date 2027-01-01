"""Which lines in a continuation came back from the prompt?

Separate any replay of a line from a return after time away. Reuse the
same upper-voice windows as the unprompted motif test. A matching line that
straddles the boundary cannot count as a fully supplied or newly played
source. It does interrupt a period of absence.
"""

import argparse
import json
from collections import defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np

from experiments.colab import sha
from experiments.compare import read, write
from experiments.listen_blind import load, parts
from experiments.metrics import bootstrap_delta
from experiments.motif import Timeline, windows
from src import score_codec as sc

PROMPT = 16
HORIZON = 32
VERSION = 1


def describe(lines, width):
    """Mark each destination attack at most once within each category."""
    earlier = {}
    recent = {}
    covered = {name: set() for name in ("any_prompt", "prompt", "continuation")}
    examples = {}
    supplied = False
    for t, group in groupby(sorted(windows(lines, width)), key=itemgetter(0)):
        current = defaultdict(list)
        for item in group:
            _, b, p, i, y, _, pattern = item
            current[pattern].append(item)
            if b < PROMPT:
                if lines[p][i + width - 1][1] < PROMPT:
                    earlier[pattern] = item
                    supplied = True
                continue
            hits = {(p, k) for k in range(i, i + width)}
            if pattern in earlier:
                covered["any_prompt"].update(hits)
            last = recent.get(pattern)
            if not last or b - last[0][1] < 8 or t - last[0][5] < 32:
                continue
            # Simultaneous copies can have different programs and pitches,
            # but the same start, timing and last bar.
            previous = min(last, key=lambda a: (a[2] != p, abs(y - a[4]), a[2]))
            a, bar, q, j, base, _, _ = previous
            if bar >= PROMPT:
                source = "continuation"
            elif lines[q][j + width - 1][1] < PROMPT:
                source = "prompt"
            else:
                continue
            covered[source].update(hits)
            if source not in examples:
                examples[source] = {
                    "bars": [bar + 1, b + 1],
                    "ticks": [a, t],
                    "programs": [q, p],
                    "semitones": y - base,
                    "attacks": [[dt, y + dy] for dt, dy in pattern],
                }
        recent.update(current)
    n = sum(b >= PROMPT for line in lines.values() for _, b, _ in line)
    result = {"eligible": supplied, "attacks": n}
    for key, heard in covered.items():
        result[key] = bool(heard)
        result[key + "_share"] = len(heard) / n if n else None
    return result, examples


def compare(folders, vocab, width):
    codec, timeline = sc.ScoreCodec(vocab), Timeline(vocab)
    sources = {}
    results = {"recorded": {}}
    witnesses = {"recorded": {}}
    recorded = {}
    for folder in folders:
        name = str(folder)
        if name in results:
            raise ValueError("Repeated input folder")
        study = read(folder / "result.json")
        spec = study["manifest"]
        if spec["start"] != PROMPT + 1 or spec["horizon"] != HORIZON:
            raise ValueError("Expected 16 prompt bars and 32 later bars")
        if spec.get("recorded_outline") or spec.get("recorded_profile"):
            raise ValueError("Omit runs given the future arrangement or reuse rate")
        sources[name] = sha(folder / "result.json")
        results[name], witnesses[name] = {}, {}
        if recorded and recorded.keys() != study["songs"].keys():
            raise ValueError("Different songs in the continuation panels")
        for sid in study["songs"]:
            raw, candidate = load(folder, sid)
            reference, prefix = parts(raw, codec)
            free, heard = parts(candidate, codec)
            if not np.array_equal(heard, prefix):
                raise ValueError("Mismatched opening")
            versions = [(name, free)]
            if sid in recorded:
                if not np.array_equal(recorded[sid], reference):
                    raise ValueError("Different recorded continuation")
            else:
                recorded[sid] = reference
                versions.append(("recorded", reference))
            for label, rows in versions:
                lines, bars = timeline.lines(rows, PROMPT + HORIZON)
                if bars != PROMPT + HORIZON:
                    results[label][sid] = None
                    continue
                values, examples = describe(lines, width)
                results[label][sid] = values
                if examples:
                    witnesses[label][sid] = examples
    keys = [k for k in recorded if all(r[k] is not None for r in results.values())]
    if not keys:
        raise ValueError("No complete pairs")
    valid = {label: {k: table[k] for k in keys} for label, table in results.items()}
    fields = valid["recorded"][keys[0]].keys()
    summary = {}
    for label, table in valid.items():
        row = {"complete": sum(v is not None for v in results[label].values())}
        for field in fields:
            vals = [v[field] for v in table.values() if v[field] is not None]
            row[field] = {
                "n": len(vals),
                "sum": sum(vals),
                "mean": float(np.mean(vals)) if vals else None,
            }
        summary[label] = row
    base = str(folders[0])
    differences = {
        label: {field: bootstrap_delta(valid[base], table, field) for field in fields}
        for label, table in valid.items()
        if label != base
    }
    return {
        "version": VERSION,
        "width": width,
        "paired": keys,
        "sources": sources,
        "control": base,
        "summary": summary,
        "changes": differences,
        "songs": results,
        "witnesses": witnesses,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, choices=(8, 12), default=12)
    args = p.parse_args()
    with np.load(args.cache, allow_pickle=False) as cache:
        vocab = json.loads(str(cache["vocab"]))
    data = compare(args.folders, vocab, args.width)
    write(args.out, data)
    print("Paired songs", len(data["paired"]))
    for name, row in data["summary"].items():
        print(
            name,
            *(
                row[k]["sum"]
                for k in ("eligible", "any_prompt", "prompt", "continuation")
            ),
        )


if __name__ == "__main__":
    main()
