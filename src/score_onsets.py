"""Commit to the number of simultaneous pitches before drawing the first one.

The expanded score stays unchanged. After the first note position, predict
one positive count for this program and tick. Each remaining note consumes
one of those slots. Its event and position are deterministic. Only the
within-note predictor sees the remaining count, so even a partial backbone
prefix can be evaluated without consulting future rows.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import score_codec as sc

VERSION = 2
# Trace field only. Score rows retain the regular ten columns.
SIZE = sc.COLUMNS

# Quantiles of distinct simultaneous pitches by zero-based General MIDI
# program on Lakh Clean train, including references. Reproduce and verify
# with experiments.chord_tail. Used only by the optional sampling policy.
# fmt: off
LAKH_Q999 = (
    10, 7, 7, 7, 7, 7, 6, 6, 5, 8, 5, 5, 6, 4, 5, 4,
    8, 7, 10, 7, 6, 5, 5, 5, 7, 8, 7, 7, 6, 7, 7, 6,
    5, 3, 4, 3, 5, 4, 4, 3, 5, 5, 5, 4, 5, 7, 7, 4,
    7, 7, 7, 7, 7, 5, 6, 5, 7, 6, 6, 9, 7, 8, 7, 5,
    6, 5, 5, 4, 4, 5, 5, 6, 4, 6, 8, 4, 5, 4, 4, 5,
    5, 5, 5, 5, 6, 4, 5, 5, 5, 6, 6, 5, 6, 6, 8, 8,
    6, 6, 5, 5, 5, 6, 6, 6, 4, 7, 6, 4, 5, 5, 4, 4,
    8, 3, 5, 5, 4, 4, 5, 5, 6, 7, 7, 4, 7, 4, 5, 8,
)
# Same quantile over active four-position groups aligned to each bar.
# Reproduce with experiments.beat_density on Lakh Clean train.
LAKH_BEAT_Q999 = (
    24, 16, 15, 15, 14, 14, 16, 14, 13, 18, 12, 12, 17, 16, 10, 15,
    21, 17, 25, 16, 10, 12, 10, 16, 20, 24, 18, 18, 16, 17, 19, 18,
    7, 6, 9, 6, 12, 10, 13, 8, 12, 12, 10, 8, 12, 14, 21, 8,
    18, 12, 18, 10, 14, 12, 12, 13, 12, 12, 13, 18, 15, 18, 15, 12,
    11, 10, 10, 8, 8, 10, 10, 13, 9, 12, 30, 12, 8, 9, 12, 12,
    10, 13, 12, 9, 20, 12, 13, 12, 14, 8, 12, 12, 13, 24, 18, 20,
    12, 20, 13, 12, 12, 15, 13, 24, 12, 18, 18, 12, 12, 8, 16, 11,
    27, 8, 12, 8, 12, 12, 9, 8, 18, 12, 14, 14, 13, 9, 7, 16,
)
# fmt: on


def excess_width(rows):
    """Zero after the first group at the program cutoff. Negative means below it."""
    last = rows[-1]
    if last[sc.KIND] != sc.NOTE or last[sc.PROGRAM] <= sc.DRUM:
        return -1
    limit = LAKH_Q999[last[sc.PROGRAM] - 2]
    width = 0
    for row in reversed(rows):
        if row[sc.KIND] != sc.NOTE or row[sc.A] != last[sc.A]:
            break
        width += 1
    return width - limit


def excess_beat(rows):
    """Signed excess for the part being written in this group of four ticks."""
    last = rows[-1]
    if last[sc.KIND] != sc.NOTE or last[sc.PROGRAM] <= sc.DRUM:
        return -1
    beat = (last[sc.A] - 1) // 4
    count = 0
    for row in reversed(rows):
        if row[sc.KIND] != sc.NOTE or (row[sc.A] - 1) // 4 != beat:
            break
        count += 1
    return count - LAKH_BEAT_Q999[last[sc.PROGRAM] - 2]


def tail_shift(note, stop, same, advance, excess, *, decay=4):
    """Bound the *joint* event and tick mass without distorting other odds.

    All arguments are log weights after legal masking and temperature.
    Stop and advance are log sums of their respective alternatives. Advance
    is -inf at the last tick. Use logits throughout for saturated predictions.
    """
    total = torch.logaddexp(same, advance)
    alternatives = torch.logaddexp(note + advance, stop + total)
    log_odds = note + same - alternatives
    log_limit = -(1 + excess) * math.log(decay)
    limit_odds = log_limit - torch.log1p(-torch.exp(log_limit))
    onset_shift = (limit_odds - log_odds).clamp_max(0)
    event_shift = torch.logaddexp(same + onset_shift, advance) - total
    return event_shift, onset_shift


def train_prior(items, strength=64):
    """Program-specific log probabilities, shrunk toward all written onsets.

    Only training windows contribute. References pay no count loss so they
    do not add another observation. Every possible count has finite mass.
    """
    if strength <= 0:
        raise ValueError("Smoothing strength must be positive")
    hist = np.zeros((sc.PROGRAMS + 1, sc.PITCHES), dtype=np.float64)
    for window in items:
        rows = np.asarray(window)
        notes = np.flatnonzero(rows[:, sc.KIND] == sc.NOTE)
        if not len(notes):
            continue
        boundary = (np.diff(notes) > 1) | (np.diff(rows[notes, sc.A]) != 0)
        start = np.flatnonzero(np.r_[True, boundary])
        widths = np.diff(np.r_[start, len(notes)])
        pg = rows[notes[start], sc.PROGRAM]
        if np.any((pg < 1) | (pg > sc.PROGRAMS)) or np.any(
            widths > np.where(pg == sc.DRUM, sc.DRUMS, sc.PITCHES)
        ):
            raise ValueError("Invalid program or simultaneous note count")
        np.add.at(hist, (pg, widths - 1), 1)
    pooled = hist.sum(axis=0) + 1 / sc.PITCHES
    hist += strength * (pooled / pooled.sum())
    return torch.from_numpy(np.log(hist / hist.sum(axis=1, keepdims=True))).float()


def remaining(rows):
    """Encode the current note's inclusive countdown. Headers separate parts."""
    note = rows[..., sc.KIND] == sc.NOTE
    a = rows[..., sc.A]
    same = note[:, :-1] & note[:, 1:] & (a[:, :-1] == a[:, 1:])
    idx = torch.arange(rows.size(1), device=rows.device)
    ends = torch.where(F.pad(same, (0, 1)), rows.size(1), idx)
    last = ends.flip(1).cummin(1).values.flip(1)
    return torch.where(note, last - idx + 1, 0)


def carried(values):
    """How many pitches did the previous commitment leave for this tick?"""
    return F.pad((values[:, :-1] - 1).clamp_min(0), (1, 0))


def deterministic(scores, where, token):
    """A consumed commitment contributes zero event or position cost."""
    ids = torch.arange(scores.size(-1), device=scores.device)
    fixed = torch.where(ids == token[..., None], 0.0, -1e4)
    return torch.where(where[..., None], fixed.to(scores.dtype), scores)


class OnsetHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.size = nn.Sequential(nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, sc.PITCHES))
        self.register_buffer("prior", torch.zeros(sc.PROGRAMS + 1, sc.PITCHES))
        nn.init.normal_(self.size[-1].weight, std=0.002)
        nn.init.zeros_(self.size[-1].bias)
        self.condition = nn.Embedding(sc.PITCHES + 1, dim, padding_idx=0)
        nn.init.normal_(self.condition.weight, std=0.1)
        with torch.no_grad():
            self.condition.weight[0].zero_()

    def predict(self, state, position, program, program_id):
        """State after NOTE. The program and new onset are both known."""
        scores = self.size(state + position + program)
        scores = scores + self.prior[program_id].to(scores.dtype)
        invalid = torch.arange(sc.PITCHES, device=state.device) >= sc.DRUMS
        return scores.masked_fill((program_id == sc.DRUM)[..., None] & invalid, -1e4)

    def forward(self, state, count):
        return state + self.condition(count).to(state.dtype)


def cost(scores, total, pending):
    # All continuation probabilities are paid once at the onset. Right
    # padding, headers and exact reference events never pay for a count.
    truth = torch.where((total > 0) & (pending == 0), total - 1, -1)
    return F.cross_entropy(
        scores.flatten(0, 1), truth.flatten(), ignore_index=-1, reduction="none"
    ).view_as(truth)
