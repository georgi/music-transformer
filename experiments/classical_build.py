"""Prepare, screen and round-trip OpenScore movements before any data splitting."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np

from experiments import openscore as oscore
from src import classical as cl
from src import compound_codec as cc
from src import score_codec as sc

CACHE = Path("data/research/classical/scores")
CONTEXT = 8192


@lru_cache(maxsize=1)
def codec():
    return sc.ScoreCodec(cl.vocabulary())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def nearest(values, grid):
    levels = np.asarray(grid)
    hi = np.searchsorted(levels, values).clip(1, len(grid) - 1)
    return hi - (values - levels[hi - 1] < levels[hi] - values)


def normalize(events, stats):
    x = np.asarray(events, dtype=np.int32)
    if len(x) < 96:
        raise oscore.Exclude("short")
    stats["attacks"] = len(x)
    keep = (x[:, 2] >= 21) & (x[:, 2] <= 109)
    stats["outside"] = int((~keep).sum())
    x = x[keep]
    if len(x) < 96:
        raise oscore.Exclude("pitch_loss")
    # Keep one observed velocity-duration pair, preferring a clear attack.
    order = np.lexsort((-x[:, 4], -x[:, 3], x[:, 2], x[:, 1], x[:, 0]))
    x = x[order]
    same = np.all(x[1:, :3] == x[:-1, :3], axis=1)
    stats["collisions"] = int(same.sum())
    x = x[np.r_[True, ~same]]
    # Do not let duration rounding mask the next attack of the same key.
    by_key = np.lexsort((x[:, 0], x[:, 2], x[:, 1]))
    a, b = by_key[:-1], by_key[1:]
    repeated = np.all(x[a, 1:3] == x[b, 1:3], axis=1)
    max_d = np.full(len(x), cl.DURATIONS[-1])
    max_d[a[repeated]] = x[b[repeated], 0] - x[a[repeated], 0]
    level = nearest(x[:, 4], cl.DURATIONS)
    legal = np.searchsorted(cl.DURATIONS, max_d, side="right") - 1
    idx = np.minimum(level, legal)
    stats["long"] = int((x[:, 4] > cl.DURATIONS[-1]).sum())
    stats["overlap"] = int((level > legal).sum())
    stats["duration_edited"] = int((x[:, 4] != np.asarray(cl.DURATIONS)[idx]).sum())
    x[:, 4] = idx
    x[:, 3] = nearest(x[:, 3], cl.VELOCITIES)
    return x


def screen(meters, x, stats):
    n = len(meters)
    counts = np.bincount(x[:, 5], minlength=n)
    bars = np.flatnonzero(counts)
    active = len(bars)
    longest = int(np.max(np.diff(np.r_[-1, bars, n])) - 1)
    players = np.bincount(x[:, 1], minlength=len(cl.SLOTS))
    prog, visits = np.unique(
        np.unique(x[:, 5] * 128 + x[:, 1]) % 128, return_counts=True
    )
    stats.update(
        notes=len(x),
        bars=n,
        parts=int((players > 0).sum()),
        active_bars=active,
        longest_silence=longest,
        meters=sorted({f"{a}/{b}" for a, b in meters}),
        slots=prog.tolist(),
        velocity_bins=len(np.unique(x[:, 3])),
    )
    if n < 12 or len(x) < max(96, 2 * n):
        raise oscore.Exclude("short")
    if active < 0.7 * n or longest > 12:
        raise oscore.Exclude("sparse")
    if np.count_nonzero((players[prog] >= 16) & (visits >= 4)) < 2:
        raise oscore.Exclude("few_parts")
    if len(np.unique(x[:, 2])) < 10:
        raise oscore.Exclude("limited_pitch")
    if stats["outside"] > stats["attacks"] * 0.005:
        raise oscore.Exclude("pitch_loss")
    if stats["collisions"] > stats["attacks"] * 0.01:
        raise oscore.Exclude("collisions")
    if stats["long"] > len(x) * 0.01 or stats["overlap"] > len(x) * 0.025:
        raise oscore.Exclude("durations")
    if stats["rounded_onsets"] > stats["written_attacks"] * 0.1:
        raise oscore.Exclude("timing")
    if stats["detached_ties"] > max(3, len(x) * 0.01):
        raise oscore.Exclude("broken_ties")
    if np.unique(x[:, 0] * 128 + x[:, 1], return_counts=True)[1].max() > 12:
        raise oscore.Exclude("cluster")


def pack(meters, notes):
    c = codec()
    v = c.vocab
    bar = (
        np.arange(len(meters)) * 2
        + np.r_[0, np.bincount(notes[:, 5], minlength=len(meters)).cumsum()[:-1]]
    )
    rows = np.zeros((len(notes) + 2 * len(meters), 6), dtype="<i2")
    rows[bar, 0] = c.bar
    rows[bar + 1, 0] = [v[f"TimeSig_{n}/{d}"] for n, d in meters]
    ix = np.arange(len(notes)) + 2 * (notes[:, 5] + 1)
    rows[ix, 0] = c.note
    rows[ix, 1] = c.positions[1 + notes[:, 6]]
    rows[ix, 2] = c.programs[2 + notes[:, 1]]
    rows[ix, 3] = c.pitches[notes[:, 2] - 20]
    rows[ix, 4] = c.velocities[1 + notes[:, 3]]
    rows[ix, 5] = c.durations[1 + notes[:, 4]]
    return rows


def verify(rows, stats):
    c = codec()
    ids = cc.decode(rows, c.vocab).astype("<u2")
    packed = cc.encode(ids, c.vocab)
    blocks = list(c.windows(packed, CONTEXT))
    expanded = np.concatenate([c.decode(w[:, :5]) for w in blocks])
    if not np.array_equal(expanded, rows):
        raise ValueError("Lossy score round-trip")
    if any(w[:, sc.COUNT].sum() == 0 for w in blocks):
        raise oscore.Exclude("silent_window")
    stats.update(
        tokens=len(ids),
        windows=len(blocks),
        max_rows=max(map(len, blocks)),
        targets=sum(len(w) - 1 for w in blocks),
        explicit=sum(int((w[:, sc.KIND] == sc.NOTE).sum()) for w in blocks),
    )
    if stats["explicit"] < stats["notes"] * 0.18:
        raise oscore.Exclude("repetition")
    return ids


def movement(parts, start, stop, stats):
    measures = oscore.align(parts, start, stop, stats)
    order = oscore.repeat_order(parts[0][1][start:stop])
    stats["written_bars"] = len(measures)
    stats["repeated_bars"] = len(order) - len(measures)
    meters, events = oscore.perform(measures, order, stats)
    x = normalize(events, stats)
    screen(meters, x, stats)
    return verify(pack(meters, x), stats)


def convert(task):
    path, member, out = task
    source = path.stem
    info = oscore.identity(source, member)
    try:
        root, info["mxl_sha256"] = oscore.read_score(path, member)
        parts = oscore.parts(root, source)
        ranges = oscore.movement_ranges(parts[0][1], source)
    except oscore.Exclude as e:
        return [dict(info, status=str(e))]
    records = []
    for number, (start, stop) in enumerate(ranges, 1):
        stats = defaultdict(int)
        record = dict(info, movement=number, from_bar=start, to_bar=stop)
        try:
            ids = movement(parts, start, stop, stats)
            blob = ids.tobytes()
            key = digest(blob)
            (out / (key + ".u16")).write_bytes(blob)
            record.update(digest=key, status="accepted")
        except oscore.Exclude as e:
            record.update(status=str(e))
        records.append({**record, **stats})
    return records


def build(folder, out, workers, fetch):
    start = monotonic()
    out.mkdir(exist_ok=True, parents=True)
    files = list(oscore.sources(folder, fetch))
    print("Verified", len(files), "source files", flush=True)
    ledger = out / "candidates.jsonl"
    counts = Counter()
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        ledger.with_suffix(".part").open("w") as f,
    ):
        for i, rows in enumerate(pool.map(convert, [(p, n, out) for p, n in files]), 1):
            for r in rows:
                counts[r["status"]] += 1
                print(json.dumps(r, sort_keys=True, ensure_ascii=False), file=f)
            if i % 50 == 0 or i == len(files):
                f.flush()
                print(
                    i,
                    "/",
                    len(files),
                    counts["accepted"],
                    "accepted",
                    round(monotonic() - start, 1),
                    "s",
                    flush=True,
                )
    ledger.with_suffix(".part").replace(ledger)
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=oscore.ROOT)
    p.add_argument("--out", type=Path, default=CACHE)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    build(args.sources, args.out, args.workers, args.fetch)
