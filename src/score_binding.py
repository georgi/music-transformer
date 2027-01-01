"""A shared action for playing a part from an earlier passage or outline.

An outline event can name an older bar but the detail stream is required
to use the most *recent* occurrence of a part. Resolve this difference
without looking at any target reference. During training and sampling,
sum the unnormalized masses for "follow the outline" and the ordinary
lag action. This preserves the likelihood of each original score event.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import outline as ol
from . import score_codec as sc
from .score_pointer import sources

VERSION = 1
PASSAGE_VERSION = 1
SPAN = 4
MIN_LAG = 8
MIN_OVERLAP = 0.60


def passage_labels(rows, codec):
    """Encode the four-bar cue charged at its first meter.

    Compare performed (position, program, pitch) sets excluding drums.
    Find the best *non-overlapping* earlier group with the same meters.
    Nearby matches compete so a four-bar vamp doesn't become a long return
    by pointing past a closer occurrence. At ties take the most recent.
    Only the training labels look ahead. Nothing is appended to the score.
    """
    bars = np.flatnonzero(rows[:, 0] == codec.bar)
    meters = rows[bars + 1, 0]
    n = len(bars)
    labels = np.zeros(n, dtype=np.int16)
    if n < MIN_LAG + SPAN:
        return labels
    use = (rows[:, 0] == codec.note) & (rows[:, 2] != codec.vocab["Program_-1"])
    where = (rows[:, 0] == codec.bar).cumsum()[use] - 1
    pos, pg, pitch = rows[use, 1:4].T.astype(np.int64)
    size = len(codec.vocab) + 1
    keys, inverse = np.unique((pos * size + pg) * size + pitch, return_inverse=True)
    # Counts of common pitches are exact integers at this grid resolution.
    active = np.zeros((n, len(keys)), dtype=np.float32)
    active[where, inverse] = 1
    notes = active.sum(1)
    shared = active @ active.T
    overlap = shared / np.maximum(1, notes[:, None] + notes[None, :] - shared)
    m = n - SPAN + 1
    group = sum(overlap[i : i + m, i : i + m] for i in range(SPAN)) / SPAN
    matches = meters[:, None] == meters[None, :]
    for i in range(SPAN):
        group[~matches[i : i + m, i : i + m]] = 0
    # A common ending alone cannot trigger a cue several bars too early.
    group[overlap[:m, :m] < MIN_OVERLAP] = 0
    i = MIN_LAG
    while i < m:
        labels[i] = sc.NEW
        recent_first = group[i, max(0, i - sc.MAX_LAG) : i - SPAN + 1][::-1]
        best = int(recent_first.argmax())
        lag = SPAN + best
        if lag >= MIN_LAG and recent_first[best] >= MIN_OVERLAP:
            labels[i] += lag
            i += SPAN
        else:
            i += 1
    return labels


class PassageCodec(sc.ScoreCodec):
    """Predict an optional four-bar source just before playing its first bar."""

    def sections(self, packed, context=8192, *, references=True):
        if self.profile or not references:
            raise ValueError("Passage cues require ordinary score references")
        for block, rows in super().sections(packed, context, references=references):
            block[block[:, sc.KIND] == sc.BAR, sc.B] = passage_labels(rows, self)
            yield block, rows


class Passage:
    """Causal cue state. The remaining three bars require no extra choices."""

    def __init__(self):
        self.meters = []
        self.lag = self.left = 0

    def options(self, length, meter):
        played = len(self.meters)
        if self.left or played < MIN_LAG or length - played < SPAN:
            return (0,)
        return [sc.NEW] + [
            sc.NEW + lag
            for lag in range(MIN_LAG, min(played, sc.MAX_LAG) + 1)
            if self.meters[-lag] == meter
        ]

    def start_bar(self, meter, choice):
        self.meters.append(meter)
        if self.left:
            self.left -= 1
        else:
            self.lag = max(0, choice - sc.NEW)
            self.left = SPAN - 1 if self.lag else 0


def destinations(target, *, passage=False):
    """Map each track to an earlier legal lag, or zero when unavailable.

    The shifted target starts one row after BOS or CONT. A new part's
    address is its unshifted row number. For an existing part, use only
    the links in already completed bars. As in the incremental grammar,
    a missing instrument or a different meter means no shared action.
    """
    batch, size = target.shape[:2]
    starts, _, candidates = sources(target)
    rows = target.flatten(0, 1)
    kind = rows[:, sc.KIND]
    b = starts // size
    measure = rows[starts, sc.MEASURE]

    def table(event, field=sc.A):
        j = torch.where(kind == event)[0]
        result = target.new_zeros(batch, sc.MAX_BARS + 1)
        result[j // size, rows[j, sc.MEASURE]] = rows[j, field]
        return result

    meter = table(sc.BAR)
    if passage:
        cues = F.pad(table(sc.BAR, sc.B), (SPAN - 1, 0))
        guide = cues.unfold(1, SPAN, 1).amax(-1)
    else:
        guide = table(ol.OUTLINE)
    lag = (guide[b, measure] - sc.NEW).clamp_min(0)
    same = meter[b, measure] == meter[b, (measure - lag).clamp_min(0)]
    link = rows[starts, sc.LINK]
    root = F.pad(torch.where(link > 0, link, starts % size + 1), (1, 0))
    earlier = root[candidates]
    goal = earlier.gather(1, (lag - 1).clamp_min(0)[:, None])
    match = (earlier == goal).long().argmax(dim=1) + 1
    available = same & (lag > 0) & (goal[:, 0] > 0)
    return starts, torch.where(available, match, 0)


class OutlineBinding(nn.Module):
    def __init__(self, dim, *, passage=False):
        super().__init__()
        self.passage = passage
        self.score = nn.Sequential(nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, 1))

    def combine(self, base, states, lag):
        idx = lag[:, None]
        ordinary = base.gather(1, idx)
        combined = torch.logaddexp(ordinary.float(), self.score(states).float())
        values = torch.where(idx > 0, combined.to(base.dtype), ordinary)
        return base.scatter(1, idx, values)

    def forward(self, logits, states, target, *, selected=False, last=False):
        starts, lag = destinations(target, passage=self.passage)
        if last:
            if not torch.all(target[:, -1, sc.KIND] == sc.TRACK):
                raise ValueError("The final query must be a track")
            lag = lag[starts % target.size(1) == target.size(1) - 1]
            selected = True
        if selected:
            return self.combine(logits, states, lag)
        base = logits.flatten(0, 1)
        updated = self.combine(base[starts], states.flatten(0, 1)[starts], lag)
        return base.index_copy(0, starts, updated).view_as(logits)

    def step(self, logits, state, score, program, choices):
        matches = score.reference_features(program, choices)[:, 1]
        if not matches.any():
            return logits
        lag = choices[matches.argmax()] - sc.NEW
        value = torch.logaddexp(logits[lag].float(), self.score(state)[0].float())
        out = logits.clone()
        out[lag] = value.to(out.dtype)
        return out
