"""Offline duplicate selection experiment. Keep only real attribute pairs, never edit the cache."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from experiments.midi_audit import DATA, OUTPUT, song_stream, vocabulary
from experiments.midi_distributions import DOCS, save_csv
from src import compound_codec as cc
from src import score_codec as sc
from src.event_data import note_keys

POLICIES = ("first", "same_duration", "loudest", "longest", "bounded")


def next_gap(rows, codec):
    """Steps until next attack on the same instrument and pitch in the prepared music."""
    mask = rows[:, 0] == codec.note
    hits = rows[mask]
    bars = (rows[:, 0] == codec.bar).cumsum()[mask] - 1
    meters = codec.meter[rows[:, 0]]
    lengths = np.array(codec.limits, dtype=np.int64)[meters[meters > 0]]
    ticks = (lengths.cumsum() - lengths)[bars] + codec.position[hits[:, 1]] - 1
    voice = codec.program[hits[:, 2]].astype(np.int64) * 128 + codec.pitch[hits[:, 3]]
    order = np.lexsort((ticks, voice))
    gap = np.full(len(hits), sc.DURATIONS + 1, dtype=np.int64)
    same = np.diff(voice[order]) == 0
    gap[order[:-1][same]] = np.diff(ticks[order])[same]
    if np.any(gap <= 0):
        raise ValueError("Nonunique normalized onsets")
    return gap


def variants(packed, codec, policies=POLICIES):
    """Group once. Only change the attributes of ordinary pitched notes."""
    x = packed[cc.model_rows(packed, codec.vocab)]
    idx, keys = note_keys(x, codec.vocab)
    _, first, owner = np.unique(keys, return_index=True, return_inverse=True)
    base = codec.prepare(packed)
    where = np.flatnonzero(base[:, 0] == codec.note)
    if not np.array_equal(base[where], x[idx[first]]):
        raise ValueError("Unexpected event ordering")
    notes = x[idx]
    v = codec.velocity[notes[:, 4]].astype(int)
    t = codec.duration[notes[:, 5]].astype(int)
    pg = codec.program[notes[first, 2]]
    pitched = (pg >= 2) & (pg < 122)
    gap = next_gap(base, codec)
    for name in policies:
        if name not in POLICIES:
            raise ValueError(f"Unknown policy {name}")
        if name == "first":
            chosen = first
        else:
            allowed = pitched[owner]
            if name == "same_duration":
                allowed &= t == t[first][owner]
            if name == "bounded":
                allowed &= t <= np.maximum(t[first], gap)[owner]
            value = t * 16 + v if name == "longest" else v * 64 + t
            score = np.where(allowed, value, -1)
            best = np.full(len(first), -1)
            np.maximum.at(best, owner, score)
            winners = np.flatnonzero(score == best[owner])
            chosen = first.copy()
            # A tied rank implies identical attributes. Either row is equivalent.
            chosen[owner[winners]] = winners
            chosen[~pitched] = first[~pitched]
        rows = base.copy()
        rows[where, 4:6] = notes[chosen, 4:6]
        dv, dt = v[chosen] - v[first], t[chosen] - t[first]
        more = (t[chosen] > gap) & (t[first] <= gap) & pitched
        if name == "bounded" and more.any():
            raise ValueError("Bounded variant introduced an overlap")
        stats = {
            "notes": len(where),
            "pitched": int(pitched.sum()),
            "changed": int(((dv != 0) | (dt != 0)).sum()),
            "louder": int((dv > 0).sum()),
            "softer": int((dv < 0).sum()),
            "longer": int((dt > 0).sum()),
            "shorter": int((dt < 0).sum()),
            "pitched_min_duration": int(((t[chosen] == 1) & pitched).sum()),
            "overlapping": int(((t[chosen] > gap) & pitched).sum()),
            "new_overlaps": int(more.sum()),
        }
        yield name, rows, stats


def evaluate(data, root, docs, context=8192, *, full=False):
    codec = sc.ScoreCodec(vocabulary(data))
    with (root / "replay.csv").open(newline="") as f:
        sample = {r["digest"] for r in csv.DictReader(f) if r["sample"] == "1"}
    with np.load(root / "train_metrics.npz", allow_pickle=False) as z:
        tail = set(z["digest"][z["conflict_share"] >= 0.20])
        expected = {
            k: (int(n), int(w), int(t))
            for k, n, w, t in zip(
                z["digest"], z["notes"], z["windows"], z["targets"], strict=True
            )
        }
    complete_pair = ("first", "bounded")
    pending = set(expected) if full else sample | tail
    count = len(pending)
    results = {(g, p): Counter() for g in ("sample", "conflict_tail") for p in POLICIES}
    if full:
        results.update({("training", name): Counter() for name in complete_pair})
    start = monotonic()
    temp = root / "choices.csv.part"
    with temp.open("w", newline="") as f:
        writer = None
        for _, h, ids in song_stream(data, codec.vocab):
            if h not in pending:
                continue
            pending.remove(h)
            study = h in sample or h in tail
            policies = POLICIES if study else complete_pair
            for name, rows, stats in variants(
                cc.encode(ids, codec.vocab), codec, policies
            ):
                # Full baseline already measured. Outside the paired comparison,
                # only re-encode songs whose note attributes actually changed.
                notes, windows, targets = expected[h]
                if notes != stats["notes"]:
                    raise ValueError(f"Wrong prepared count for {h}")
                if study or stats["changed"]:
                    windows = targets = notes = 0
                    for block in codec.windows(rows, context):
                        n = int(block[:, sc.COUNT].sum())
                        if n:
                            notes += n
                            windows += 1
                            targets += len(block) - 1
                if notes != expected[h][0] or (
                    name == "first" and (notes, windows, targets) != expected[h]
                ):
                    raise ValueError(f"Different baseline score {h}")
                stats.update(
                    {
                        "songs": 1,
                        "windows": windows,
                        "targets": targets,
                        "split_songs": int(windows > 1),
                    }
                )
                if full and name in complete_pair:
                    results["training", name].update(stats)
                for group, cohort in [("sample", sample), ("conflict_tail", tail)]:
                    if h in cohort:
                        results[group, name].update(stats)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=["digest", "policy", *stats])
                    writer.writeheader()
                writer.writerow({"digest": h, "policy": name, **stats})
            if len(pending) % (10000 if full else 500) == 0:
                print(
                    count - len(pending),
                    "of",
                    count,
                    round(monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
    if pending:
        raise ValueError("Missing duplicate-policy replays")
    temp.replace(root / "choices.csv")
    docs.mkdir(parents=True, exist_ok=True)
    save_csv(
        docs / "choices.csv",
        (
            {"cohort": g, "policy": name, **dict(row)}
            for (g, name), row in results.items()
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also measure bounded selection on every training song",
    )
    args = parser.parse_args()
    evaluate(args.data, args.root, args.docs, args.context, full=args.full)
