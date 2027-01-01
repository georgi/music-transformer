"""Drill down from a review row to the source file without exporting raw music."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from symusic import Score

from experiments.midi_audit import DATA, OUTPUT, SOURCES
from experiments.midi_raw import archive_path, midi_members


def describe(blob):
    score = Score.from_midi(blob)
    tracks = []
    timeline = []
    pitches = Counter()
    for t in score.tracks:
        if not t.notes:
            continue
        a = t.notes.numpy()
        ts, pitch, vel, dur = [
            a[k].astype(np.int64) for k in ("time", "pitch", "velocity", "duration")
        ]
        pg = -1 if t.is_drum else int(t.program)
        lo, hi = (27, 88) if t.is_drum else (21, 109)
        outside = pitch[(pitch < lo) | (pitch > hi)]
        pitches.update(map(int, outside))
        chords = np.unique(ts, return_counts=True)[1]
        timeline.extend(zip(map(int, ts), [pg] * len(ts)))
        controls = [
            (int(c.time), int(c.number), int(c.value))
            for c in t.controls
            if c.number in (7, 11, 64)
        ]
        tracks.append(
            {
                "name": t.name[:64],
                "program": pg,
                "notes": len(ts),
                "from": int(ts.min()),
                "to": int(ts.max()),
                "pitch_range": [int(pitch.min()), int(pitch.max())],
                "oob": len(outside),
                "velocities": list(map(int, np.percentile(vel, [0, 50, 100]))),
                "median_duration": float(np.median(dur)),
                "peak_chord": int(chords.max()),
                "exact_duplicate_keys": int(len(ts) - len(np.unique(ts * 128 + pitch))),
                "common_pitches": Counter(map(int, pitch)).most_common(4),
                "control_count": len(controls),
                "control_start": controls[:4],
                "control_end": controls[-2:],
                "first": np.column_stack([ts, pitch, dur, vel])[:6].tolist(),
            }
        )
    tracks.sort(key=lambda t: -t["notes"])
    timeline.sort()
    starts = np.unique([x[0] for x in timeline])
    i = int(np.argmax(np.diff(starts))) if len(starts) > 1 else 0
    return {
        "tpq": int(score.tpq),
        "end": int(score.end()),
        "tempos": len(score.tempos),
        "meters": [
            (int(t.time), int(t.numerator), int(t.denominator))
            for t in score.time_signatures[:12]
        ],
        "largest_gap": starts[i : i + 2].tolist(),
        "first_programs": [pg for _, pg in timeline[:48]],
        "outside": pitches.most_common(12),
        "tracks": tracks,
    }


def inspect(data, root, prefixes):
    with np.load(root / "train_metrics.npz", allow_pickle=False) as z:
        ids = z["digest"]
        names = z["filename"]
        sources = z["source"]
    selected = {s: {} for s in SOURCES}
    for prefix in prefixes:
        ix = np.flatnonzero(np.char.startswith(ids, prefix))
        if len(ix) != 1:
            raise ValueError(f"{prefix}: expected one digest, got {len(ix)}")
        i = ix[0]
        selected[sources[i]][str(names[i])] = str(ids[i])
    dest = root / "cases"
    dest.mkdir(exist_ok=True)

    def extract(src):
        pending = selected[src]
        if not pending:
            return
        for name, _, blob in midi_members(archive_path(data, src), src, pending):
            h = pending.pop(name)
            row = {"digest": h, "source": src, "file": name, **describe(blob)}
            (dest / (h + ".json")).write_text(
                json.dumps(row, indent=2, ensure_ascii=False) + "\n"
            )
            if not pending:
                break
        if pending:
            raise ValueError(f"Missing files in {src}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract, SOURCES))
    print("Inspected", len(set(prefixes)), "training inputs", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument(
        "prefixes", nargs="+", help="Unique digest prefixes in training data"
    )
    args = parser.parse_args()
    inspect(args.data, args.root, args.prefixes)
