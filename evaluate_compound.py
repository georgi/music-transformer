"""Compare generated MIDI with the Lakh validation split using bar-level diagnostics."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from symusic import Score

from song_structure import analyze, bars

LAGS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)
PARTS = ("all", "pitched", "drums")
MAX_BARS = 512  # Bound quadratic work on sparse generations.


def part_metrics(seq):
    if not any(seq):
        return None
    stats = analyze(seq)
    profile = {}
    for lag in LAGS:
        if lag >= len(seq):
            break
        # Match song_structure.similarity, including zero for two rests.
        scores = (len(a & b) / max(1, len(a | b)) for a, b in zip(seq, seq[lag:]))
        profile[str(lag)] = round(mean(scores), 5)
    return {
        "active_bars": sum(map(bool, seq)),
        "active_in_first_32": any(seq[:32]),
        "loop_share": round(stats["loop_share"], 5),
        "longest_loop": stats["longest_loop"],
        "period": stats["period"],
        "first_return": stats["returns"][0] if stats["returns"] else None,
        "similarity": profile,
    }


def describe(seq):
    """Keep simultaneous parts on the original timeline, including silent bars."""
    if not any(seq):
        raise ValueError("No representable notes")
    body = seq[:-1][:MAX_BARS]
    return {
        "bars": len(seq),
        "analyzed_bars": len(body),
        "all": part_metrics(body),
        "pitched": part_metrics([{n for n in bar if n[1] != "-1"} for bar in body]),
        "drums": part_metrics([{n for n in bar if n[1] == "-1"} for bar in body]),
    }


def validation(cache, vocab):
    with np.load(cache, allow_pickle=False) as data:
        if json.loads(str(data["vocab"])) != vocab:
            raise ValueError("Validation cache vocabulary does not match tokenizer")
        lengths = data["validation_lengths"]
        ids = data["validation"]
    if ids.ndim != 1 or not len(lengths) or sum(lengths) != len(ids):
        raise ValueError("Expected the original flat Lakh REMI cache")
    names = {i: name for name, i in vocab.items()}
    for song in np.split(ids, lengths.cumsum()[:-1]):
        yield describe(bars(names[i] for i in song.tolist()))


def read_sample(path, tok):
    row = {}
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text())
            if not isinstance(meta, dict):
                raise TypeError("Expected a JSON object")
            if isinstance(meta.get("eos"), bool):
                row["eos"] = meta["eos"]
            if meta.get("error"):
                return {**row, "error": str(meta["error"])}
        except (OSError, TypeError, ValueError) as exc:
            row["metadata_error"] = str(exc)
    if not path.exists():
        return {**row, "error": "Missing MIDI file"}
    try:
        score = Score(path)
        row["notes"] = score.note_num()
        if not row["notes"]:
            raise ValueError("Empty MIDI file")
        if any(
            note.duration <= 0 or note.time < 0 or not 0 <= note.pitch < 128
            for track in score.tracks
            for note in track.notes
        ):
            raise ValueError("Invalid note timing or pitch")
        onsets = Counter(note.time for track in score.tracks for note in track.notes)
        row["max_simultaneous"] = max(onsets.values())
        row["distinct_onsets"] = len(onsets)
        seq = bars(tok(score).tokens)
    except (
        OSError,
        ValueError,
        RuntimeError,
        IndexError,
        KeyError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        return {**row, "error": f"{type(exc).__name__}: {exc}"}
    if not any(seq):
        return {**row, "error": "No representable notes"}
    return {**row, **describe(seq)}


def average(values):
    return round(mean(values), 5) if values else None


def summarize(rows):
    valid = [r for r in rows if "error" not in r]
    result = {
        "total": len(rows),
        "valid": len(valid),
        "under_8_bars": sum(r["bars"] < 8 for r in valid),
        "over_analysis_limit": sum(r["bars"] - 1 > MAX_BARS for r in valid),
        "median_bars": median(r["bars"] for r in valid) if valid else None,
    }
    for part in PARTS:
        tracks = [r[part] for r in valid if r[part]]
        eligible = [r[part] for r in valid if r[part] and r["analyzed_bars"] >= 12]
        # Fixed-horizon comparisons avoid rewarding longer outputs with more
        # opportunities to exhibit a return. Return indices are 1-based starts.
        first_32 = [
            r[part]["first_return"]
            for r in valid
            if r["analyzed_bars"] >= 32 and r[part] and r[part]["active_in_first_32"]
        ]
        profile = {}
        counts = {}
        for lag in map(str, LAGS):
            values = [r["similarity"][lag] for r in tracks if lag in r["similarity"]]
            profile[lag] = average(values)
            counts[lag] = len(values)
        result[part] = {
            "songs": len(tracks),
            "mean_loop_share": average([r["loop_share"] for r in tracks]),
            "songs_with_loop_8plus_bars": sum(r["longest_loop"] >= 8 for r in tracks),
            "first_32_eligible": len(first_32),
            "first_32_return_rate": average(
                [pair is not None and pair[1] + 3 <= 32 for pair in first_32]
            ),
            "return_eligible": len(eligible),
            "return_rate": average([r["first_return"] is not None for r in eligible]),
            "mean_similarity": profile,
            "similarity_song_counts": counts,
        }
    return result


def evaluate(samples, cache):
    try:
        from src.music_corpus import tokenizer
    except ModuleNotFoundError as exc:
        if exc.name != "src":
            raise
        from music_corpus import tokenizer

    paths = sorted(
        {
            p.with_suffix(".mid")
            for p in samples.glob("sample-*")
            if p.suffix in {".mid", ".json"}
        }
    )
    if not paths:
        raise ValueError(f"No sample-*.mid or sample-*.json files in {samples}")
    tok = tokenizer()
    rows = {path.name: read_sample(path, tok) for path in paths}
    summary = summarize(list(rows.values()))
    observed = [r for r in rows.values() if "eos" in r]
    summary["eos_observed"] = len(observed)
    summary["eos_count"] = sum(r["eos"] for r in observed)
    summary["eos_under_8_bars"] = sum(
        r["eos"] and r.get("bars", 8) < 8 for r in observed
    )
    return {
        "method": {
            "scope": f"First {MAX_BARS} bars at most, excluding the potentially incomplete final bar. Total bars include that bar.",
            "aggregation": "Equal weight per song. Silent parts are excluded. Remaining rests stay in place.",
            "returns": "Four-bar recurrence after contrast. Requires at least 12 analyzed bars. Compare similar durations.",
            "stopping": "Under eight bars flags short output. Only explicit eos metadata confirms the stop token.",
        },
        "generated": summary,
        "validation": summarize(list(validation(cache, tok.vocab))),
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/lakh.npz"))
    parser.add_argument("--out", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    report = evaluate(args.samples, args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for group in ("generated", "validation"):
        row = report[group]
        print(
            f"{group} {row['valid']}/{row['total']} valid, median bars {row['median_bars']}, mean pitched loop share {row['pitched']['mean_loop_share']}, pitched return rate {row['pitched']['return_rate']}"
        )
    print(args.out)


if __name__ == "__main__":
    main()
