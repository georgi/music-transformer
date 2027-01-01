"""Measure the raw archives and replay the Score input pipeline, without training.

Use scan for an archive pass and a Score replay. Use all to add grid
experiments and first-note comparisons. Use summarize for cached scans.
The digest of every training song is checked against the selected manifest.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np

from src import compound_codec as cc
from src import score_codec as sc
from src import score_supplement as extra
from src.event_data import note_keys

DATA = Path("data")
OUTPUT = DATA / "research" / "midi-audit"
SOURCES = ("clean", "pdmx", "lmd-full")


def manifests(data):
    for row in json.loads((data / "manifest.json").read_text()):
        yield {**row, "source": "clean"}
    for suffix, split in [("manifest", "train"), ("reserved", "reserved")]:
        with (data / "training/wide" / (suffix + ".jsonl")).open() as f:
            for line in f:
                yield {**json.loads(line), "split": split}


def song_stream(data, vocab):
    base = data / "lakh.npz"
    wide = data / "training/wide/train.npz"
    with np.load(base, allow_pickle=False) as z:
        clean = z["train_lengths"]
    meta, supplement = extra.metadata(wide, extra.checksum(base), vocab)
    rows = (r for r in manifests(data) if r["split"] == "train")
    for path, lengths in [(base, clean), (wide, supplement)]:
        check = hashlib.sha256(lengths.astype("<i8", copy=False).tobytes())
        for ids in extra.flat_songs(path, lengths):
            row = next(rows, None)
            h = hashlib.sha256(ids).hexdigest()
            if (
                row is None
                or h != row["digest"]
                or (row["source"] == "clean") != (path == base)
            ):
                raise ValueError(f"Incorrect training manifest for {h}")
            check.update(ids)
            yield row["source"], h, ids
        if path == wide and check.hexdigest() != meta["payload_sha256"]:
            raise ValueError("Supplement checksum mismatch")
    if next(rows, None) is not None:
        raise ValueError("Training manifest longer than cache")


@lru_cache(maxsize=1)
def vocabulary(data):
    with np.load(data / "lakh.npz", allow_pickle=False) as z:
        return json.loads(str(z["vocab"]))


def quantized_collisions(packed, vocab):
    """Count dropped notes that disagree with the actual retained representative."""
    rows = packed[cc.model_rows(packed, vocab)]
    idx, keys = note_keys(rows, vocab)
    if not len(idx):
        return 0, 0, 0
    _, first, owner = np.unique(keys, return_index=True, return_inverse=True)
    lost = len(idx) - len(first)
    if not lost:
        return len(idx), 0, 0
    attrs = rows[idx, 4:6]
    return len(idx), lost, int(np.any(attrs != attrs[first[owner]], axis=1).sum())


def score_metrics(ids, codec, context):
    """Use exactly the same section boundaries, order and reference tags as training."""
    packed = cc.encode(ids, codec.vocab)
    before, dropped, conflicts = quantized_collisions(packed, codec.vocab)
    fields = Counter(
        {
            "remi_notes": before,
            "collapsed": dropped,
            "conflicts": conflicts,
            "remi_tokens": len(ids),
            "windows": 0,
            "silent_windows": 0,
            "targets": 0,
            "tracks": 0,
            "copied": 0,
            "direct": 0,
            "max_targets": 0,
            "declarations": 0,
            "reference_tracks": 0,
            "empty_bars": 0,
            "bars": 0,
            "busiest_bar": 0,
        }
    )
    hist = {}
    sections = []
    explicit = []
    activity = []
    for block, rows in codec.sections(packed, context):
        hits = rows[:, 0] == codec.note
        n = int(hits.sum())
        if int(block[:, sc.COUNT].sum()) != n:
            raise ValueError("Corrupt Score note accounting")
        counts = np.bincount(
            (rows[:, 0] == codec.bar).cumsum()[hits] - 1,
            minlength=int((rows[:, 0] == codec.bar).sum()),
        )
        activity.append(counts > 0)
        fields["bars"] += len(counts)
        fields["empty_bars"] += int((counts == 0).sum())
        if not n:
            fields["silent_windows"] += 1
            continue
        kinds = block[:, sc.KIND]
        direct = kinds == sc.NOTE
        tracks = kinds == sc.TRACK
        fields["busiest_bar"] = max(fields["busiest_bar"], int(counts.max()))
        fields["windows"] += 1
        fields["targets"] += len(block) - 1
        fields["max_targets"] = max(fields["max_targets"], len(block) - 1)
        fields["direct"] += int(direct.sum())
        fields["copied"] += n - int(direct.sum())
        fields["tracks"] += int(tracks.sum())
        fields["reference_tracks"] += int((tracks & (block[:, sc.B] != sc.NEW)).sum())
        fields["declarations"] += int((kinds == sc.DECLARE).sum())
        explicit.append(block[direct, sc.VELOCITY : sc.PROGRAM + 1])
        sections.append(rows[hits])
    notes = np.concatenate(sections) if sections else np.empty((0, 6), dtype=np.int16)
    if len(notes) != before - dropped or fields["direct"] + fields["copied"] != len(
        notes
    ):
        raise ValueError("Collapsed note count disagrees with training")
    pg = codec.program[notes[:, 2]]
    dur = codec.duration[notes[:, 5]]
    vel = codec.velocity[notes[:, 4]]
    # Counts in full performed notes and in NOTE targets can differ due to references.
    hist["program"] = np.bincount(pg, minlength=sc.PROGRAMS + 1)
    # Counting empty measures across windows catches gaps spanning many silent blocks.
    live = (
        np.flatnonzero(np.concatenate(activity))
        if activity
        else np.array([], dtype=int)
    )
    fields["empty_run"] = int(np.diff(np.r_[-1, live, fields["bars"]]).max() - 1)
    direct_vel, direct_dur, direct_pg = (
        np.concatenate(explicit) if explicit else np.empty((0, 3), dtype=np.int16)
    ).T
    hist["direct_program"] = np.bincount(direct_pg, minlength=sc.PROGRAMS + 1)
    hist["direct_duration"] = np.bincount(direct_dur, minlength=sc.DURATIONS + 1)
    hist["direct_velocity"] = np.bincount(direct_vel, minlength=sc.DYNAMICS + 1)
    hist["drum_duration"] = np.bincount(dur[pg == sc.DRUM], minlength=sc.DURATIONS + 1)
    hist["pitched_duration"] = np.bincount(
        dur[(pg >= 2) & (pg < 122)], minlength=sc.DURATIONS + 1
    )
    fields["pitched_short"] = int(hist["pitched_duration"][1])
    fields["drum_short"] = int(hist["drum_duration"][1])
    hist["duration"] = np.bincount(dur, minlength=sc.DURATIONS + 1)
    hist["velocity"] = np.bincount(vel, minlength=sc.DYNAMICS + 1)
    hist["position"] = np.bincount(
        codec.position[notes[:, 1]], minlength=sc.POSITIONS + 1
    )
    hist["pitch"] = np.bincount(
        codec.pitch[notes[pg != sc.DRUM, 3]], minlength=sc.PITCHES + 1
    )
    hist["drum_pitch"] = np.bincount(
        codec.pitch[notes[pg == sc.DRUM, 3]], minlength=sc.DRUMS + 1
    )
    hist["meter"] = np.bincount(codec.meter[packed[:, 0]], minlength=len(codec.meters))
    hist["meter"][0] = 0
    melodic = hist["program"][2:122]
    fx = hist["program"][122:].sum()
    fields.update(
        {
            "notes": len(notes),
            "pitched": int(melodic.sum()),
            "drums": int((pg == sc.DRUM).sum()),
            "effects": int(fx),
            "programs": int((melodic > 0).sum()),
            "small_programs": int(((melodic > 0) & (melodic < 16)).sum()),
            "tiny_notes": int(melodic[melodic < 16].sum()),
            "velocity_bins": int(np.count_nonzero(hist["velocity"])),
            "min_duration": int(hist["duration"][1]),
            "max_duration": int(hist["duration"][-1]),
            "velocity_top": int(hist["velocity"][-1]),
            "meter_types": int(np.count_nonzero(hist["meter"])),
        }
    )
    return dict(fields), hist


def init_score(data, context):
    global _codec, _context
    _codec, _context = sc.ScoreCodec(vocabulary(data)), context


def measure_song(item):
    source, digest, ids = item
    result, hist = score_metrics(ids, _codec, _context)
    return dict(source=source, digest=digest, **result), hist


def write_scores(data, out, workers, context):
    out.mkdir(exist_ok=True, parents=True)
    temp = out / "scores.csv.part"
    total, start = {}, monotonic()
    with (
        temp.open("w", newline="") as f,
        get_context("spawn").Pool(
            workers, initializer=init_score, initargs=(data, context)
        ) as pool,
    ):
        stream = song_stream(data, vocabulary(data))
        for i, (row, hist) in enumerate(
            pool.imap(measure_song, stream, chunksize=16), 1
        ):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            dest = total.setdefault(row["source"], {})
            for field, counts in hist.items():
                if field not in dest:
                    dest[field] = np.zeros_like(counts)
                dest[field] += counts
            if i % 10000 == 0:
                print(f"Score {i:,} songs | {monotonic() - start:.1f}s", flush=True)
    temp.replace(out / "scores.csv")
    metadata = {
        "context": context,
        "songs": i,
        "seconds": round(monotonic() - start, 1),
        "histograms": {
            s: {k: v.tolist() for k, v in h.items()} for s, h in total.items()
        },
    }
    (out / "scores.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Score {i:,} songs | {metadata['seconds']}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["scan", "scores", "raw", "all", "summarize"])
    parser.add_argument("--docs", type=Path, default=Path("docs/quality/midi"))
    parser.add_argument(
        "--quality", type=Path, help="Also join existing arrangement_quality files"
    )
    parser.add_argument(
        "--sample", type=int, default=2048, help="Songs in the paired grid replay"
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    if args.workers < 1 or args.sample < 1:
        parser.error("Workers and sample size must be positive")
    if args.stage in ("scan", "all") and set(args.sources) != set(SOURCES):
        parser.error(
            "Use raw for a source subset. The complete report needs all sources."
        )
    if args.stage in ("scores", "scan", "all"):
        write_scores(args.data, args.out, args.workers, args.context)
    if args.stage in ("raw", "scan", "all"):
        from experiments.midi_raw import write_raw

        write_raw(args.data, args.out, args.sources, args.workers)
    if args.stage in ("scan", "all", "summarize"):
        from experiments.midi_distributions import analyze
        from experiments.midi_report import make_report

        analyze(args.data, args.out, args.docs, args.quality)
        if args.stage == "all":
            from experiments.midi_grid import probe_all
            from experiments.midi_replay import replay

            probe_all(args.data, args.out, args.workers)
            replay(args.data, args.out, args.sample, args.context, args.workers)
            from experiments.midi_choices import evaluate
            from experiments.midi_conflicts import summarize

            summarize(args.data, args.out, args.docs)
            evaluate(args.data, args.out, args.docs, args.context, full=True)
        make_report(args.out, args.docs, with_replay=args.stage != "scan")
        print("Wrote", args.docs / "explore.html", flush=True)


if __name__ == "__main__":
    main()
