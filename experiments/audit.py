"""Reconstruct the clean training and validation scores and audit every field."""

import argparse
import json
from pathlib import Path

import numpy as np

from src import compound_codec
from src import score_codec as sc
from src.event_data import note_keys
from src.outline import OUTLINE, OutlineCodec
from src.outline import VERSION as OUTLINE_VERSION


def measure_song(rows, codec, context=8192):
    v = codec.vocab
    body = rows[compound_codec.model_rows(rows, v)]
    notes, keys = note_keys(body, v)
    base = len(v) + 1
    exact = (keys * base + body[notes, 4]) * base + body[notes, 5]
    run = (body[1:] == body[:-1]).all(1) & (body[1:, 0] == codec.note)
    longest = int(np.diff(np.r_[0, np.flatnonzero(~run) + 1, len(body)]).max())
    cleaned = codec.prepare(rows)
    windows = list(codec.windows(rows, context))
    # The unpredicted side information is dropped before decoding. This catches
    # any accidental reliance on the training-only representation of a target.
    restored = np.concatenate([codec.decode(w[:, :5]) for w in windows])
    if not np.array_equal(cleaned, restored):
        raise ValueError("Unfaithful score round trip")
    counts = [int(w[:, sc.COUNT].sum()) for w in windows]
    played = int((cleaned[:, 0] == codec.note).sum())
    if sum(counts) != played or len(np.unique(keys)) != played:
        raise ValueError("Incorrect note accounting")
    extra = {}
    if isinstance(codec, OutlineCodec):
        guide = np.concatenate([w[w[:, sc.KIND] == OUTLINE] for w in windows])
        extra = {
            "outline_bars": len(guide),
            "outline_similar": int((guide[:, sc.A] > sc.NEW).sum()),
            "outline_distant": int((guide[:, sc.A] >= sc.NEW + 8).sum()),
            "outline_melodic": int((guide[:, sc.B] > 1).sum()),
        }
    return {
        **extra,
        "notes": len(notes),
        "duplicate_keys": len(notes) - played,
        "identical_duplicates": len(notes) - len(np.unique(exact)),
        "adjacent_identical": int(run.sum()),
        "longest_run": longest,
        "clean_notes": played,
        "chronological_rows": len(cleaned),
        "chronological_fits": int(len(cleaned) + 2 <= context),
        "score_fits": int(len(windows) == 1),
        "score_rows": sum(map(len, windows)),
        "score_windows": len(windows),
        "score_silent": counts.count(0),
        "referenced_notes": played
        - sum(int((w[:, sc.KIND] == sc.NOTE).sum()) for w in windows),
    }


def audit(cache, context=8192, *, outline=False):
    with np.load(cache, allow_pickle=False) as data:
        cls = OutlineCodec if outline else sc.ScoreCodec
        codec = cls(json.loads(str(data["vocab"])))
        result = {
            "context": context,
            "score_codec": sc.VERSION,
            "outline": OUTLINE_VERSION if outline else None,
            "source_sha256": str(data["source_sha256"]),
        }
        for part in ("validation", "train"):
            songs = np.split(data[part], data[part + "_lengths"].cumsum()[:-1])
            records = []
            for j, song in enumerate(songs):
                record = measure_song(song, codec, context)
                records.append(record)
                if (j + 1) % 1000 == 0:
                    print(part, j + 1, flush=True)
            metrics = {k: sum(r[k] for r in records) for k in records[0]}
            metrics["longest_run"] = max(r["longest_run"] for r in records)
            metrics["songs"] = len(records)
            metrics["median_score_rows"] = float(
                np.median([r["score_rows"] for r in records])
            )
            metrics["median_chronological_rows"] = float(
                np.median([r["chronological_rows"] for r in records])
            )
            result[part] = metrics
            print(part, metrics, flush=True)
            del songs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/lakh.npz"))
    parser.add_argument("--work", type=Path, default=Path("data/research"))
    parser.add_argument("--outline", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    cache = compound_codec.build_cache(args.data, args.work / "compound.npz")
    result = audit(cache, outline=args.outline)
    name = "audit-outline.json" if args.outline else "audit.json"
    (args.work / name).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
