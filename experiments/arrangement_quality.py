"""Measure the music the player sees. Only read the pretraining partition.

Measurements are diagnostics and model inputs. None are listening labels.
A song is one observation, including all its voices and all its measures.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.colab import sha, supplement_info
from experiments.extra_midi import score_codec
from src import compound_codec as cc
from src import score_supplement as extra
from src.music_corpus import LAKH_SHA

ROOT = Path("data/research/quality")
VERSION = 1
SOURCES = ("clean", "pdmx", "lmd-full")


def fraction(x):
    return float(np.mean(x)) if len(x) else 0.0


def longest(flags):
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def entropy(values):
    counts = np.bincount(values)
    p = counts[counts > 0] / max(1, len(values))
    return float(-(p * np.log2(p)).sum())


def cycles(ticks, programs, pitch, meter):
    """Match the whole pitched arrangement, not just drums, chords or one part.

    Bar equality here ignores dynamics and gates. A long unchanging run and
    a repetition separated by a contrasting section are distinct signals.
    """
    bars = len(meter)
    if not len(ticks):
        return 0.0, 0.0, 0.0
    bar = ticks // 64
    counts = np.bincount(bar, minlength=bars)
    live = counts > 0
    key = np.column_stack([ticks % 64, programs, pitch]).astype(np.uint8).tobytes()
    labels = {}
    ids = np.zeros(bars, dtype=int)
    start = 0
    for i, n in enumerate(counts.tolist()):
        if n:
            end = start + 3 * n
            bar_key = (int(meter[i]), key[start:end])
            ids[i] = labels.setdefault(bar_key, len(labels) + 1)
            start = end
    best, share = 0, 0.0
    for lag in (1, 2, 3, 4, 6, 8):
        if lag * 2 > bars:
            continue
        same = (ids[lag:] == ids[:-lag]) & live[lag:]
        share = max(share, float(same.sum() / max(1, live[lag:].sum())))
        run = longest(same)
        if run >= lag:
            best = max(best, run + lag)
    return float(len(labels) / max(1, live.sum())), share, best / max(1, bars)


def features(packed, codec):
    """Describe density, orchestration, harmonic texture, timing and form."""
    x = codec.prepare(packed)
    hit = x[:, 0] == codec.note
    all_notes = int(hit.sum())
    raw_notes = int((packed[:, 0] == codec.note).sum())
    bar = (x[:, 0] == codec.bar).cumsum()[hit] - 1
    m = codec.meter[x[:, 0]]
    meter = m[m > 0]
    bars = len(meter)
    if not bars or not all_notes:
        raise ValueError("Empty performance")
    programs = codec.program[x[hit, 2]].astype(np.int32) - 2
    pos = codec.position[x[hit, 1]].astype(np.int32) - 1
    pitched = (programs >= 0) & (programs < 120)
    ticks = (bar * 64 + pos)[pitched]
    pg = programs[pitched]
    pitch = codec.pitch[x[hit, 3][pitched]].astype(np.int32) + 20
    vel = codec.velocity[x[hit, 4][pitched]].astype(np.int32)
    dur = codec.duration[x[hit, 5][pitched]].astype(np.int32)
    n = len(pitch)
    denom = max(1, n)
    per_bar = np.bincount(bar[pitched], minlength=bars)
    live = np.bincount(bar, minlength=bars) > 0
    # Use integer keys so one part never collides with an adjacent bar.
    onset = ticks * 128 + pg
    _, widths = np.unique(onset, return_counts=True)
    total = np.unique(ticks, return_counts=True)[1]
    by_voice = np.bincount(pg, minlength=128)
    repeat = np.diff(onset) == 0
    # The codec orders a player's chord from low to high.
    adjacent = (np.diff(pitch) == 1) & repeat
    unison = n - len(np.unique(ticks * 128 + pitch))
    bar_pitch = (ticks // 64) * 12 + pitch % 12
    pcs = np.bincount(np.unique(bar_pitch) // 12, minlength=bars)
    nonempty = per_bar[per_bar > 0]
    unique, regular, run = cycles(ticks, pg, pitch, meter)
    duration = entropy(dur)
    # Reattacks while the previous note should still be held. Same player
    # and same MIDI pitch only, across barlines including meter changes.
    limits = np.asarray(codec.limits, dtype=int)[meter]
    t = (limits.cumsum() - limits)[bar[pitched]] + pos[pitched]
    voice = pg * 128 + pitch
    order = np.lexsort((t, voice))
    interval = np.diff(t[order])
    same_key = np.diff(voice[order]) == 0
    overlaps = (same_key & (interval < dur[order][:-1] - 1)).sum() / denom
    # Ending and long-gap signals are evidence only in context.
    idx = bar[pitched] >= max(0, bars - 2)
    last = int(t.max(initial=0))
    close = t + dur > last
    active = bar[pitched][close]
    final_load = len(active) / max(1, float(total.mean()) if n else 1.0)
    melody_floor = 0.0
    if n:
        order = np.lexsort((-pitch, t))
        melody = pitch[order][np.r_[True, np.diff(t[order]) != 0]]
        melody_floor = fraction(np.abs(np.diff(melody)) > 12)
    return {
        "bars": bars,
        "notes": all_notes,
        "pitched": n,
        "players": int((by_voice >= 16).sum()),
        "empty_run": longest(~live),
        "empty_fraction": fraction(~live),
        "quiet_run": longest(per_bar == 0),
        "pitched_bar_fraction": fraction(per_bar > 0),
        "drum_share": fraction(programs < 0),
        "fx_share": fraction(programs >= 120),
        "collapse": 1.0 - all_notes / max(1, raw_notes),
        "pitched_density": n / bars,
        "bar_spread": float(per_bar.std() / max(1.0, per_bar.mean())),
        "last_two_density": float(idx.sum() / max(1.0, min(bars, 2) * n / bars)),
        "end_load": final_load,
        "unison": unison / denom,
        "voice_dominance": float(by_voice.max() / denom),
        "stack_peak": int(widths.max(initial=0)),
        "large_stack_share": int(widths[widths >= 6].sum()) / denom,
        "texture_peak": int(total.max(initial=0)),
        "texture_mean": float(n / max(1, len(total))),
        "chord_adjacency": float(adjacent.sum() / denom),
        "held_overlap": float(overlaps),
        "pitch_entropy": entropy(pitch),
        "pitch_max_share": float(np.bincount(pitch).max(initial=0) / denom),
        "pitch_class_entropy": entropy(pitch % 12),
        "pitch_classes_bar": float(pcs.sum() / max(1, len(nonempty))),
        "melody_leaps": melody_floor,
        "very_short_share": fraction(dur <= 1),
        "duration_entropy": duration,
        "vel_entropy": entropy(vel),
        "vel_spread": float(vel.std()) if n else 0.0,
        "off_beat_share": fraction(ticks % 4 != 0),
        "grid_entropy": entropy(ticks % 4),
        "distinct_bars": unique,
        "cyclic_share": regular,
        "loop_run_share": run,
        "tiny_parts": float(by_voice[by_voice < 16].sum() / denom),
    }


def digest(ids):
    return hashlib.sha256(ids.astype("<u2", copy=False).tobytes()).hexdigest()


def group_key(row):
    return hashlib.sha256(row.get("group", row["digest"]).encode()).hexdigest()


def records(source, base, manifest, pack, *, reserve=0):
    """Yield the exact flat token stream and manifest entry in training order."""
    if source == "clean":
        if reserve:
            raise ValueError("Original splits are fixed")
        with np.load(base, allow_pickle=False) as data:
            if (
                str(data["source"]) != LAKH_SHA
                or json.loads(str(data["vocab"])) != score_codec().vocab
            ):
                raise ValueError("Unknown corpus")
            lengths = data["train_lengths"]
        rows = [r for r in json.loads(manifest.read_text()) if r["split"] == "train"]
        path = base
    else:
        if source not in SOURCES or pack is None:
            raise ValueError("Provide the requested supplement")
        path = pack / "train.npz"
        info = supplement_info(path, sha(base))
        _, lengths = extra.metadata(path, info["base_sha256"], score_codec().vocab)
        rows = [
            json.loads(line)
            for line in (pack / "manifest.jsonl").read_text().splitlines()
        ]
        if reserve:
            if info.get("reserved_per_source") or len(info["sources"]) != 1:
                raise ValueError("Only reserve from an unsplit single source")
            hold = sorted(
                rows,
                key=lambda r: hashlib.sha256(
                    ("music-development-v1/" + r["digest"]).encode()
                ).digest(),
            )[:reserve]
            withheld = {r["digest"] for r in hold}
            rows = [r if r["digest"] not in withheld else None for r in rows]
    index = 0
    for i, (r, ids) in enumerate(
        zip(rows, extra.flat_songs(path, lengths), strict=True)
    ):
        if r is None or r.get("source", "clean") != source:
            continue
        if digest(ids) != r["digest"] or len(ids) != r["tokens"]:
            raise ValueError("Song does not match its provenance")
        yield (
            {
                "id": r["digest"],
                "group": group_key(r),
                "source": source,
                "number": index,
                "offset": i,
            },
            ids,
        )
        index += 1
    if not index:
        raise ValueError(f"No training songs from {source}")


def measure(source, base, manifest, pack, dest, reserve=0):
    codec = score_codec()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".pending")
    with tmp.open("w") as f:
        for i, (row, ids) in enumerate(
            records(source, base, manifest, pack, reserve=reserve), 1
        ):
            values = features(cc.encode(ids, codec.vocab), codec)
            f.write(json.dumps({**row, "features": values}, allow_nan=False) + "\n")
            if i % 2500 == 0:
                print(source, i, "measured", flush=True)
    tmp.replace(dest)
    report = {
        "version": VERSION,
        "songs": i,
        "source": source,
        "reserved": reserve,
        "base_sha256": sha(base),
        "file_sha256": sha(dest),
        "features_sha256": sha(Path(__file__)),
        "pack_sha256": sha(pack / "train.npz") if pack is not None else None,
    }
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified", source, i, report["file_sha256"], flush=True)


def read(path):
    report = json.loads(path.with_suffix(".json").read_text())
    if report["file_sha256"] != sha(path) or report["features_sha256"] != sha(
        Path(__file__)
    ):
        raise ValueError("Changed music measurements or code")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    if len(rows) != report["songs"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Wrong song count")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=SOURCES)
    p.add_argument("--base", type=Path, default=Path("data/lakh.npz"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p.add_argument("--pack", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--reserve", type=int, default=0)
    a = p.parse_args()
    measure(
        a.source,
        a.base,
        a.manifest,
        a.pack,
        a.dest or ROOT / (a.source + ".jsonl"),
        a.reserve,
    )
