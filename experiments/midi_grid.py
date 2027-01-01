"""Measure the scope of a finer onset grid on identical MIDI input.

Compare adjacent distinct onsets of the same (program, pitch). Exclude meters
requiring different grid scales and any case where a four-step replay disagrees
with the actual stored score. Does not assume extra events improve the music.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from symusic import Score

from experiments.midi_audit import DATA, OUTPUT, SOURCES, manifests
from experiments.midi_raw import archive_path, midi_members

STEPS = (4, 8, 12, 16)


def positions(score):
    tracks = []
    for i, t in enumerate(score.tracks):
        if not t.notes:
            continue
        a = t.notes.numpy()
        lo, hi = (27, 88) if t.is_drum else (21, 109)
        good = (a["pitch"] >= lo) & (a["pitch"] <= hi)
        keys = (128 if t.is_drum else t.program) * 128 + a["pitch"].astype(np.int64)
        tracks.append(
            np.column_stack(
                [
                    keys,
                    a["time"],
                    a["duration"],
                    a["velocity"],
                    np.full(len(keys), i, dtype=np.int64),
                ]
            )[good]
        )
    events = np.concatenate(tracks) if tracks else np.empty((0, 5), dtype=np.int64)
    order = np.argsort((events[:, 0] << 32) + events[:, 1], kind="stable")
    return events[order].T


def grid_metrics(score):
    """Where are extra mergers coming from? Count distinct adjacent pairs exactly."""
    if any(
        t.denominator != 4 or t.numerator not in range(1, 7)
        for t in score.time_signatures
    ):
        return None
    tpq = int(score.tpq)
    key, tick, dur, vel, track = positions(score)
    same = key[1:] == key[:-1]
    delta = np.diff(tick)
    different = same & (delta > 0)
    exact = same & (delta == 0)
    result = {
        "in_range": len(key),
        "same_tick": int(exact.sum()),
        "exact_same_track": int((exact & (track[1:] == track[:-1])).sum()),
    }
    # Integer nearest rounding, ties toward the later tick, as in Symusic.
    # A bin of k distinct onsets loses exactly k-1 adjacent pairs.
    lost = {}
    for steps in STEPS:
        grid = (tick * (2 * steps) + tpq) // (tpq * 2)
        lost[steps] = different & (grid[1:] == grid[:-1])
        result[f"lost_{steps}"] = int(lost[steps].sum())
        if steps > 4:
            result[f"new_{steps}"] = int((lost[steps] & ~lost[4]).sum())
    x = lost[4]
    # "boundary" fields refer to the two adjacent events at each tick boundary.
    result.update(
        {
            "near": int((x & (delta * 32 <= tpq)).sum()),
            "separated": int((x & (delta * 8 >= tpq)).sum()),
            "drum_pairs": int((x & (key[1:] >= 128 * 128)).sum()),
            "same_track_boundary": int((x & (track[1:] == track[:-1])).sum()),
            "overlapping_boundary": int((x & (dur[:-1] > delta)).sum()),
            "matched_boundary": int(
                (x & (vel[:-1] == vel[1:]) & (dur[:-1] == dur[1:])).sum()
            ),
        }
    )
    return result


def probe(source, data, root):
    wanted = {
        r["file"]: r["digest"]
        for r in manifests(data)
        if r["source"] == source and r["split"] == "train"
    }
    with (root / "scores.csv").open(newline="") as f:
        scores = {
            r["digest"]: (int(r["remi_notes"]), int(r["collapsed"]))
            for r in csv.DictReader(f)
            if r["source"] == source
        }
    start = monotonic()
    path = root / (source + "-grid.csv")
    temp = path.with_suffix(".csv.part")
    used = skipped = failed = 0
    with temp.open("w", newline="") as f:
        for name, _, blob in midi_members(archive_path(data, source), source, wanted):
            h = wanted.pop(name)
            n, lost = scores.pop(h)
            row = grid_metrics(Score.from_midi(blob))
            if row is None:
                skipped += 1
                continue
            if row["in_range"] != n:
                raise ValueError(f"Pitch or import discrepancy at {h}")
            valid = row["same_tick"] + row["lost_4"] == lost
            if used + failed == 0:
                writer = csv.DictWriter(f, fieldnames=["digest", "matched", *row])
                writer.writeheader()
            used += int(valid)
            failed += int(not valid)
            writer.writerow({"digest": h, "matched": int(valid), **row})
            if (used + failed) % 20000 == 0:
                print(source, "grid", used, failed, skipped, flush=True)
    if wanted or scores:
        raise ValueError(f"Missing files for {source}")
    temp.replace(path)
    print(
        f"{source} | {used} matched, {failed} unmatched, {skipped} other meters | {monotonic() - start:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    probe_all(args.data, args.root, args.workers)


def probe_all(data, root, workers):
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        jobs = [pool.submit(probe, s, data, root) for s in SOURCES]
        for j in jobs:
            j.result()


if __name__ == "__main__":
    main()
