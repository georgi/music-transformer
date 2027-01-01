"""Causal motif-onset supervision for classical score pretraining.

Only the target builder reads the original, expanded score. The readout gets
the state at each meter, before the first part of that bar. All matching and
eligibility rules reset at a score window boundary.
"""

import math
from collections import defaultdict

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn
from torch.nn import functional as F

from . import classical as cl
from . import score_codec as sc

VERSION = 1
RUN = 8
MIN_LAG = 8
DEFAULT_WEIGHT = 0.25


def config(weight):
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Motif loss weight must be positive and finite")
    return {"version": VERSION, "run": RUN, "min_lag": MIN_LAG, "weight": weight}


def expected_events(packed, c):
    meters = c.meter[packed[:, 0]]
    mask = packed[:, 0] == c.note
    starts = np.r_[0, np.cumsum(np.asarray(c.limits)[meters[meters > 0]])]
    bars = (meters > 0).cumsum()[mask] - 1
    pos = c.position[packed[mask, 1]].astype(int) - 1
    slots = c.program[packed[mask, 2]].astype(int) - 2
    if np.any((pos < 0) | (pos >= np.diff(starts)[bars])) or np.any(
        (slots < 0) | (slots >= len(cl.SLOTS))
    ):
        raise ValueError("Invalid input time or player")
    pitch = c.pitch[packed[mask, 3]] + 20
    dur = np.asarray(cl.DURATIONS)[c.duration[packed[mask, 5]] - 1]
    vel = np.asarray(cl.VELOCITIES)[c.velocity[packed[mask, 4]] - 1]
    return (
        np.column_stack((starts[bars] + pos, slots, pitch, dur, vel)),
        pos,
        meters[meters > 0],
    )


def lines(events, bar_ids):
    """Keep attack order per part. Chords break a single-note run."""
    for player in np.unique(events[:, 1]):
        mask = events[:, 1] == player
        t, _, pitch, _, _ = events[mask].T
        dt = np.diff(t)
        alone = np.r_[True, dt > 0] & np.r_[dt > 0, True]
        valid = alone[1:] & alone[:-1] & (dt <= 3 * cl.TPQ)
        yield bar_ids[mask], pitch, dt, valid


def sequences(line, size):
    """Exact relative pitches and onset spacings. Require four distinct pitches."""
    bars, pitch, dt, valid = line
    if len(pitch) < size:
        return
    eligible = sliding_window_view(valid, size - 1).all(axis=1)
    if not eligible.any():
        return
    order = np.sort(sliding_window_view(pitch, size))
    eligible &= (np.diff(order, axis=1) > 0).sum(axis=1) >= 3
    keys = np.column_stack((dt, np.diff(pitch) + 128)).astype("u1")
    for start in np.flatnonzero(eligible):
        yield int(bars[start]), keys[start : start + size - 1].tobytes()


def matches(events, bars, n):
    """Return possible keys, matched sources, and sources of transposed-only runs.

    Row t queries a prior bar. Only the candidate set is visible to the scorer.
    Each key starts some qualifying eight-attack run that finished before t.
    Multiple occurrences can be correct. Merge overlapping target runs within
    each part so a sustained return does not provide a label at every attack.
    """
    starts = np.full(n, n)
    positive = np.zeros((n, n), dtype=bool)
    shifted = np.zeros_like(positive)
    completed = np.zeros(n, dtype=bool)
    for line in lines(events, bars):
        history = defaultdict(list)
        previous = -RUN
        for i, key in sequences((np.arange(len(line[0])), *line[1:]), RUN):
            b = int(line[0][i])
            pitch = int(line[1][i])
            when = max(b + MIN_LAG, int(line[0][i + RUN - 1]) + 1)
            starts[b] = min(starts[b], when)
            source = [(at, p) for at, p, t in history[key] if t <= b]
            if source:
                # The last attack is the earliest point when this match can be known.
                completed[int(line[0][i + RUN - 1])] = True
                if i - previous >= RUN:
                    indices = [at for at, _ in source]
                    positive[b, indices] = True
                    if all(p != pitch for _, p in source):
                        shifted[b, indices] = True
                previous = i
            history[key].append((b, pitch, when))
    possible = np.arange(n)[:, None] >= starts[None, :]
    if (positive & ~possible).any():
        raise ValueError("A target points outside its prefix")
    return possible, positive, shifted, completed


def labels(section, codec, block):
    """Match performed attacks before reference compression and random transposition.

    One sidecar per window. Column zero indexes the hidden sequence. Column
    one uses 0 for padding/ineligible, 1 for a negative, 2 for a positive.
    Never append these labels to a player's input rows.
    """
    idx = np.flatnonzero(block[:, sc.KIND] == sc.BAR)
    n = len(idx)
    if n != int((section[:, 0] == codec.bar).sum()) or n > sc.MAX_BARS:
        raise ValueError("Mismatched bars in motif targets")
    events = expected_events(section, codec)[0]
    bars = (section[:, 0] == codec.bar).cumsum()[section[:, 0] == codec.note] - 1
    allowed, pos, _, _ = matches(events, bars, n)
    out = np.zeros((sc.MAX_BARS, 2), dtype=np.int16)
    out[:n, 0] = idx
    out[:n, 1] = allowed.any(1).astype(np.int16) + pos.any(1)
    return torch.from_numpy(out)


class MotifOnset(nn.Module):
    """One logit per bar. Never used by generation or the primary note loss."""

    def __init__(self, width):
        super().__init__()
        self.head = nn.Linear(width, 1)
        # Start with a conservative 10% prior, and no gradient into the
        # shared model on the first update.
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(1 / 9))

    def forward(self, hidden, positions):
        at = positions.long().unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        values = hidden.gather(1, at)
        return self.head(values).squeeze(-1).float()

    def costs(self, hidden, targets):
        scores = self(hidden, targets[..., 0])
        code = targets[..., 1]
        loss = F.binary_cross_entropy_with_logits(
            scores, (code == 2).float(), reduction="none"
        )
        return loss.masked_fill(code == 0, 0).sum(), scores
