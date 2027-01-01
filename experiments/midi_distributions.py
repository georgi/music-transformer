"""Join raw and Score measurements by token digest. No training data is modified."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.midi_audit import DATA, OUTPUT, SOURCES, vocabulary
from experiments.midi_raw import PARSED
from src.score_codec import ScoreCodec

DOCS = Path("docs/quality/midi")
QUANTILES = [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1]
PERCENTILES = [
    "min",
    "p01",
    "p05",
    "p25",
    "p50",
    "p75",
    "p90",
    "p95",
    "p99",
    "p999",
    "max",
]


def save_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def ratio(count, total):
    """Missing denominators never pass a threshold and don't enter quantiles."""
    z = np.full(np.shape(total), np.nan)
    return np.divide(count, total, out=z, where=total > 0)


def distribution(source, population, key, values):
    x = values[np.isfinite(values)]
    if not len(x):
        return None
    data = np.r_[np.mean(x), np.quantile(x, QUANTILES)]
    return {
        "scope": population,
        "source": source,
        "property": key,
        "n": len(x),
        "nonzero": int(np.count_nonzero(x)),
        **{
            name: float(f"{v:.9g}")
            for name, v in zip(["mean", *PERCENTILES], data, strict=True)
        },
    }


def raw_ratios(d):
    pitched = d["note_ons"] - d["drum_ons"]
    d.update(
        {
            "changes_per_1k": 1000 * ratio(d["played_changes"], pitched),
            "repeated_pc_share": ratio(d["repeated_programs"], d["program_events"]),
            "changes_while_held_share": ratio(d["switched_held"], d["played_changes"]),
            "short_run_share": ratio(d["short_runs"], d["played_changes"]),
            "pedal_share": ratio(d["pedaled_ons"], pitched),
            "bend_share": ratio(d["bent_ons"], pitched),
            "muted_share": ratio(d["muted_ons"], d["note_ons"]),
            "off_grid_share": np.where(
                d["non_quarter_meter"] == 0, ratio(d["off_grid"], d["note_ons"]), np.nan
            ),
            "raw_duplicate_share": ratio(d["same_tick_duplicates"], d["note_ons"]),
            "unpaired_share": ratio(d["unpaired_ons"], d["note_ons"]),
            "raw_pitch_loss": ratio(d["drum_oob"] + d["pitched_oob"], d["note_ons"]),
            "raw_drum_share": ratio(d["drum_ons"], d["note_ons"]),
            "raw_effect_share": ratio(d["effect_ons"], pitched),
            "quarters_to_last_attack": ratio(d["last_attack"], d["tpq"]),
        }
    )


def load_raw(root, source):
    meta = json.loads((root / (source + ".json")).read_text())
    with (root / (source + ".csv")).open(newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header[-len(PARSED) :] != PARSED:
            raise ValueError(f"Unknown columns for {source}")
        names = header[5 : -len(PARSED)]
        names[names.index("tracks")] = "smf_tracks"
        raw = np.full((meta["files"], len(names)), np.nan)
        train = []
        for i, row in enumerate(rows):
            if row[4] == "ok":
                raw[i] = row[5 : -len(PARSED)]
            if row[2] == "train":
                train.append([i, row[3], row[0], row[4], *row[-len(PARSED) :]])
        if i + 1 != len(raw) or len(train) != meta["splits"]["train"]:
            raise ValueError("Incomplete raw scan")
    columns = list(zip(*train, strict=True))
    ix = np.array(columns[0], dtype=int)
    d = dict(zip(names, raw.T, strict=True))
    raw_ratios(d)
    selected = {k: v[ix] for k, v in d.items()}
    for k, x in zip(PARSED, columns[4:], strict=True):
        selected[k] = np.asarray(x, dtype=np.int64)
    for k, x in zip(["digest", "filename", "status"], columns[1:4], strict=True):
        selected[k] = np.asarray(x)
    selected["source"] = np.full(len(ix), source)
    return d, selected


def join(root, parts, quality=None):
    """Reorder by hash, never infer training identity from tar or cache order."""
    d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    idx = {h: i for i, h in enumerate(d["digest"])}
    if len(idx) != len(d["digest"]):
        raise ValueError("Duplicate training song digest")
    seen = set()
    with (root / "scores.csv").open(newline="") as f:
        rows = csv.reader(f)
        names = next(rows)[2:]
        values = np.empty((len(idx), len(names)), np.int64)
        for src, h, *row in rows:
            if h in seen or d["source"][idx[h]] != src:
                raise ValueError(f"Wrong source or duplicated digest {h}")
            seen.add(h)
            values[idx[h]] = row
    if len(seen) != len(idx):
        raise ValueError("Missing training songs in Score replay")
    if set(names) & set(d):
        raise ValueError("Ambiguous metrics")
    d.update(dict(zip(names, values.T, strict=True)))
    if quality:
        add_quality(d, idx, quality)
    return derive(d)


def add_quality(d, idx, quality):
    fields = [
        "quiet_run",
        "held_overlap",
        "stack_peak",
        "texture_peak",
        "unison",
        "voice_dominance",
        "distinct_bars",
        "loop_run_share",
        "grid_entropy",
        "pitch_entropy",
    ]
    seen = set()
    d.update({k: np.zeros(len(idx)) for k in fields})
    for src in SOURCES:
        with (quality / (src + ".jsonl")).open() as f:
            for line in f:
                rec = json.loads(line)
                i = idx[rec["id"]]
                if (
                    i in seen
                    or d["source"][i] != src
                    or rec["features"]["empty_run"] != d["empty_run"][i]
                    or rec["features"]["notes"] != d["notes"][i]
                    or rec["features"]["bars"] != d["bars"][i]
                ):
                    raise ValueError(f"Different listening panel corpus at {src} {i}")
                seen.add(i)
                for k in fields:
                    d[k][i] = rec["features"][k]
    if len(seen) != len(idx):
        raise ValueError("Incomplete musical measurements")


def derive(d):
    eligible = d["parsed_notes"] - d["parsed_oob"]
    if np.any(eligible != d["remi_notes"]):
        raise ValueError("Unexpected count between pitch filtering and REMI")
    if np.any(d["parsed_duplicates"] > d["collapsed"]):
        raise ValueError("An exact duplicate split across grid positions")
    d["grid_added"] = d["collapsed"] - d["parsed_duplicates"]
    d["parser_diff"] = d["note_ons"] - d["unpaired_ons"] - d["parsed_notes"]
    d["structure"] = d["targets"] - d["direct"]
    d.update(
        {
            "oob_share": ratio(d["parsed_oob"], d["parsed_notes"]),
            "preexisting_share": ratio(d["parsed_duplicates"], eligible),
            "grid_share": ratio(d["grid_added"], eligible),
            "collapse_share": ratio(d["collapsed"], eligible),
            "conflict_share": ratio(d["conflicts"], eligible),
            "retained_share": ratio(d["notes"], d["parsed_notes"]),
            "tiny_note_share": ratio(d["tiny_notes"], d["pitched"]),
            "targets_per_note": ratio(d["targets"], d["notes"]),
            "part_share": ratio(d["tracks"], d["targets"]),
            "structure_share": ratio(d["structure"], d["targets"]),
            "reference_share": ratio(d["copied"], d["notes"]),
            "empty_share": ratio(d["empty_bars"], d["bars"]),
            "notes_per_bar": ratio(d["notes"], d["bars"]),
            "drum_share": ratio(d["drums"], d["notes"]),
            "fx_share": ratio(d["effects"], d["notes"]),
            "short_share": ratio(d["min_duration"], d["notes"]),
            "pitched_short_share": ratio(d["pitched_short"], d["pitched"]),
            "drum_short_share": ratio(d["drum_short"], d["drums"]),
            "max_duration_share": ratio(d["max_duration"], d["notes"]),
            "loud_share": ratio(d["velocity_top"], d["notes"]),
        }
    )
    return d


def category_counts(d, mask):
    def total(k):
        return int(d[k][mask].sum())

    n = int(mask.sum())
    record = {
        "songs": n,
        "notes": total("notes"),
        "targets": total("targets"),
        "windows": total("windows"),
    }
    for k in ["notes", "targets", "windows"]:
        record[k + "_pct"] = round(100 * record[k] / int(d[k].sum()), 5)
    for k in [
        "program_events",
        "played_changes",
        "programs",
        "tracks",
        "part_share",
        "targets_per_note",
        "tiny_note_share",
        "collapse_share",
        "conflict_share",
        "grid_share",
        "oob_share",
        "reference_share",
    ]:
        x = d[k][mask]
        x = x[np.isfinite(x)]
        record[k + "_median"] = round(float(np.median(x)), 6) if len(x) else None
    for k in [
        "parsed_notes",
        "parsed_oob",
        "parsed_duplicates",
        "collapsed",
        "conflicts",
        "grid_added",
        "direct",
        "copied",
        "structure",
        "remi_tokens",
    ]:
        record[k] = total(k)
    return record


def summaries(raw, train):
    for scope, d in [("archive", raw), ("training", train)]:
        for src in ["all", *SOURCES]:
            select = slice(None) if src == "all" else d["source"] == src
            for k, values in d.items():
                if values.dtype.kind in "if":
                    row = distribution(src, scope, k, values[select])
                    if row is not None:
                        yield row


def histograms(data, root):
    codec = ScoreCodec(vocabulary(data))
    labels = {i: k.split("_", 1)[1] for k, i in codec.vocab.items() if "_" in k}
    lookup = {
        "program": codec.programs,
        "direct_program": codec.programs,
        "meter": codec.meters,
        "pitch": codec.pitches,
        "drum_pitch": codec.drums,
        "duration": codec.durations,
        "direct_duration": codec.durations,
        "pitched_duration": codec.durations,
        "drum_duration": codec.durations,
        "direct_velocity": codec.velocities,
        "velocity": codec.velocities,
        "position": codec.positions,
    }
    h = json.loads((root / "scores.json").read_text())["histograms"]
    for field, tokens in lookup.items():
        by_source = {s: np.array(h[s][field]) for s in SOURCES}
        for source, counts in [("all", sum(by_source.values())), *by_source.items()]:
            if len(counts) != len(tokens) or counts[0]:
                raise ValueError(f"Unexpected padding for {field}")
            for idx in range(1, len(tokens)):
                yield {
                    "source": source,
                    "field": field,
                    "token_value": labels[tokens[idx]],
                    "count": int(counts[idx]),
                    "share": round(float(counts[idx] / counts.sum()), 9),
                }


def save_metrics(root, metrics):
    """Keep the per-song vectors compact and never expose an incomplete cache."""
    tmp = root / "train_metrics.npz.part"
    with tmp.open("wb") as f:
        np.savez_compressed(f, **metrics)
    tmp.replace(root / "train_metrics.npz")


def analyze(data, root, docs, quality):
    docs.mkdir(parents=True, exist_ok=True)
    by_source, parts = [], []
    for source in SOURCES:
        raw, train = load_raw(root, source)
        raw["source"] = np.full(len(raw["note_ons"]), source)
        by_source.append(raw)
        parts.append(train)
    d = join(root, parts, quality)
    save_metrics(root, d)
    combined = {k: np.concatenate([x[k] for x in by_source]) for k in by_source[0]}
    save_csv(docs / "distributions.csv", summaries(combined, d))
    save_csv(docs / "token_counts.csv", histograms(data, root))
    print("Files", len(combined["source"]), "training", len(d["source"]), flush=True)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument(
        "--quality",
        type=Path,
        help="Also join the optional arrangement_quality JSONL files",
    )
    args = parser.parse_args()
    analyze(args.data, args.root, args.docs, args.quality)


if __name__ == "__main__":
    main()
