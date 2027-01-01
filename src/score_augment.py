"""Optional, deterministic training-only transformations of normalized scores.

The time grid, pitch set and tempo representation stay unchanged here. Whole-
window key changes live in score_train.Windows, where they can be sampled
afresh per visit without invalidating a single reference. These operations
can change which parts are identical, so they run *before* re-encoding.
"""

import random
from collections import Counter
from dataclasses import asdict

import numpy as np

from . import score_codec as sc
from .score_answers import Reorchestrate, _span

VERSION = 1
MODES = ("answers", "thin", "dynamics", "articulation")


def canonical(modes):
    modes = tuple(modes)
    if len(set(modes)) != len(modes) or set(modes) - set(MODES):
        raise ValueError(f"Specify distinct augmentations from {MODES}")
    return tuple(m for m in MODES if m in modes)


def ensemble(rows, codec):
    notes = np.flatnonzero(rows[:, 0] == codec.note)
    pg = codec.program[rows[notes, 2]] - 2
    keep = pg >= 0
    return notes[keep], pg[keep]


def select(pg, rng):
    """Choose a consistent subset of the pitched parts across the window."""
    programs = sorted(set(pg.tolist()))
    rng.shuffle(programs)
    return programs[: (len(programs) + 1) // 2]


def dynamics(rows, codec, rng):
    """Mix selected instruments up or down by one of the eight velocity bins."""
    idx, pg = ensemble(rows, codec)
    out = rows.copy()
    changes = {}
    for p in select(pg, rng):
        keep = idx[pg == p]
        v = codec.velocity[rows[keep, 4]]
        step = rng.choice((-1, 1))
        new = np.clip(v + step, 1, sc.DYNAMICS)
        if np.any(v != new):
            out[keep, 4] = codec.velocities[new]
            changes[p] = step
    return out, {"bins": changes, "notes": int((out[:, 4] != rows[:, 4]).sum())}


def articulation(rows, codec, rng):
    """Alter note gates together. Never start, delay or move an attack.

    Shorten by roughly a quarter, or lengthen into free space before the
    next attack by that player or the next bar. Leave existing overlaps
    alone on lengthening. Duration IDs are 1..48 in sixteenths of a 4/4 bar.
    """
    idx, pg = ensemble(rows, codec)
    marks = rows[:, 0] == codec.bar
    meters = codec.meter[rows[np.flatnonzero(marks) + 1, 0]]
    width = np.asarray(codec.limits, dtype=int)[meters]
    start = np.r_[0, width.cumsum()[:-1]]
    bar = marks.cumsum()[idx] - 1
    pos = codec.position[rows[idx, 1]].astype(int) - 1
    out = rows.copy()
    changes = {}
    for p in select(pg, rng):
        k = pg == p
        at = idx[k]
        d = codec.duration[rows[at, 5]]
        sign = rng.choice((-1, 1))
        delta = (d + 2) // 4
        if sign < 0:
            new = np.maximum(1, d - delta)
        else:
            t = start[bar[k]] + pos[k]
            # Chord tones share a start, find the next strictly later attack.
            following = np.r_[t, start[-1] + width[-1]][t.searchsorted(t, side="right")]
            room = np.minimum(width[bar[k]] - pos[k], following - t)
            new = np.maximum(d, np.minimum(d + delta, room))
        if np.any(d != new):
            out[at, 5] = codec.durations[new]
            changes[p] = sign
    return out, {"direction": changes, "notes": int((out[:, 5] != rows[:, 5]).sum())}


def thin(rows, transform, rng, protect=()):
    """Give one chordal backing part a four-bar rest inside the piece.

    Leave drums and basses alone, preserve at least two other pitched
    instruments in every affected bar, avoid cutting held notes, and
    retain the supporting instrument on both sides of the break.
    """
    codec = transform.codec
    marks = rows[:, 0] == codec.bar
    bars = np.flatnonzero(marks)
    if len(bars) < 12 or not np.all(rows[bars + 1, 0] == transform.meter):
        return rows, None
    idx, pg = ensemble(rows, codec)
    bar = marks.cumsum()[idx] - 1
    tick = 16 * bar + codec.position[rows[idx, 1]] - 1
    end = tick + transform.duration[rows[idx, 5]]
    active = np.zeros((len(bars), 128), dtype=bool)
    active[bar, pg] = True
    parts = active.sum(1)
    options = []
    for p in sorted(set(pg.tolist()) - set(protect)):
        if 32 <= p < 40 or p >= 112:
            continue
        ii = np.flatnonzero(pg == p)
        if len(ii) < 14:
            continue
        t = tick[ii]
        chords = np.flatnonzero(np.bincount(t, minlength=16 * len(bars)) >= 3)
        if len(chords) < 4:
            continue
        for start in range(4, len(bars) - 7, 4):
            stop = start + 4
            if (
                t[0] >= 16 * start
                or t[-1] < 16 * stop
                or not active[start:stop, p].all()
                or np.any(parts[start:stop] < 3)
                or ((chords >= 16 * start) & (chords < 16 * stop)).sum() < 4
            ):
                continue
            span = _span(t, end[ii], start, stop)
            if span is not None:
                options.append((p, start, idx[ii[span]]))
    if not options:
        return rows, None
    p, start, skip = rng.choice(options)
    return np.delete(rows, skip, axis=0), {
        "program": p,
        "start": start,
        "stop": start + 4,
        "notes": len(skip),
    }


class Augment:
    def __init__(self, codec, modes):
        self.codec = codec
        self.modes = canonical(modes)
        self.revoice = Reorchestrate(codec)
        if "articulation" in self.modes and not np.array_equal(
            self.revoice.duration[codec.durations[1:]], np.arange(1, sc.DURATIONS + 1)
        ):
            raise ValueError("Unexpected duration vocabulary for gate changes")

    def edit(self, section, seed):
        # Independent streams keep a mode reproducible when other modes are
        # enabled. Revoicing runs first, then subtraction, then expression.
        x = section
        trace = {}
        protect = ()
        if "answers" in self.modes:
            a = self.revoice.choose(x, seed)
            if a:
                x = self.revoice.edit(x, a)
                trace["answers"] = asdict(a)
                protect = (a.program, a.soloist)
        if "thin" in self.modes:
            x, t = thin(x, self.revoice, random.Random(seed ^ 0x7A21), protect)
            if t:
                trace["thin"] = t
        for mode, op, salt in (
            ("dynamics", dynamics, 0x3B72),
            ("articulation", articulation, 0xA621),
        ):
            if mode in self.modes:
                x, t = op(x, self.codec, random.Random(seed ^ salt))
                if t["notes"]:
                    trace[mode] = t
        return x, trace

    def variant(self, block, section, context, seed):
        x, trace = self.edit(section, seed)
        if not trace:
            return None, None
        result, _ = self.codec._encode(
            x, block[0, 0] == sc.CONT, block[-1, 0] == sc.MORE, True
        )
        if len(result) > context:
            return None, None
        delta = int(block[:, sc.COUNT].sum() - result[:, sc.COUNT].sum())
        if delta != trace.get("thin", {}).get("notes", 0):
            raise ValueError("Unexpected note count after augmentation")
        return result, trace


def schedule_stats(rows, indices, total):
    """Record the exact scheduled exposure, including the final partial epoch."""
    counts = Counter()
    notes = Counter()
    extra = changed = 0
    for _ in range(total):
        key = next(indices)
        if len(key) == 3:
            i = key[0]
            changed += 1
            for name, edits in rows.edits[i].items():
                counts[name] += 1
                notes[name] += edits["attacks" if name == "answers" else "notes"]
            extra += len(rows.variants[i]) - len(rows.items[i])
    return {
        "variants": len(rows.variants),
        "variants_sha256": rows.variants_sha,
        "synthetic_windows": changed,
        "by_transform": dict(counts),
        "affected_notes": dict(notes),
        "extra_targets": extra,
    }
