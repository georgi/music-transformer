"""A third part choice: replay the attacks, perform the expression again.

An ordinary exact reference takes precedence. For a newly written pitched
part, the otherwise unused velocity field of TRACK is a second decision.
One means free writing. Larger values name a previous part, in the same
notation as exact references. Its attack times and pitches are then known,
but every duration and velocity is predicted normally. Keep the notes in
the score so its memory and its future exact references work as usual.
"""

import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import score_codec as sc

VERSION = 1


def annotate(raw):
    """Mark the most recent copy of each timing and pitch pattern."""
    out = raw.copy()
    events = raw[:, sc.KIND]
    headers = np.flatnonzero(events != sc.NOTE).tolist()
    keys, recent = {}, {}
    for j, stop in itertools.pairwise(headers):
        if events[j] == sc.BAR:
            meter = int(raw[j, sc.A])
        if events[j] != sc.TRACK or raw[j, sc.A] == sc.DRUM:
            continue
        bar, program = int(raw[j, sc.MEASURE]), int(raw[j, sc.A])
        if raw[j, sc.B] > sc.NEW:
            # A reference updates when the pattern was last heard, even
            # though its pitches are stored elsewhere.
            key = keys[int(raw[j, sc.LINK])]
        else:
            attacks = raw[j + 1 : stop, sc.A : sc.B + 1]
            key = meter, program, attacks.tobytes()
            keys[j] = key
            lag = bar - recent.get(key, bar)
            out[j, sc.VELOCITY] = sc.NEW + (lag if lag <= sc.MAX_LAG else 0)
        recent[key] = bar
    return out


class RepriseCodec(sc.ScoreCodec):
    def sections(self, packed, context=8192, *, references=True):
        if not references or self.profile:
            raise ValueError("Reprises require ordinary scores with references")
        for raw, section in super().sections(packed, context, references=True):
            yield annotate(raw), section


def instructions(target):
    """Look up each forced attack using only rows *before* its prediction.

    The shifted target omits BOS. A full-stream root r therefore points
    straight at the first NOTE's index r in this tensor. A borrowed part
    starts one step after its own header. Once the source runs out of
    notes, allow all normal exits but no further NOTE at this track.
    """
    batch, size = target.shape[:2]
    kind = target[..., sc.KIND]
    b, j = torch.where(kind == sc.TRACK)
    headers = target[b, j]
    bar, pg = headers[:, sc.MEASURE], headers[:, sc.A]
    roots = target.new_zeros(batch, sc.MAX_BARS + 1, sc.PROGRAMS + 1)
    link = headers[:, sc.LINK]
    roots[b, bar, pg] = torch.where(link > 0, link, j + 1)
    lag = (headers[:, sc.VELOCITY] - sc.NEW).clamp_min(0)
    r = roots[b, (bar - lag).clamp_min(0), pg]
    offsets = target.new_zeros(batch, size + 1)
    valid = (lag > 0) & (r > 0) & (r <= j)
    offsets[b, j + 1] = torch.where(valid, r - (j + 1), 0)
    idx = torch.arange(size, device=target.device)
    header = torch.where(kind != sc.NOTE, idx + 1, 0).cummax(dim=1).values
    previous = F.pad(header[:, :-1], (1, 0))
    shift = offsets.gather(1, previous)
    origin = torch.where(shift < 0, idx + shift, 0)
    source = target.gather(1, origin[..., None].expand(-1, -1, 3))
    writing = (shift < 0) & (source[..., sc.KIND] == sc.NOTE)
    done = (shift < 0) & ~writing
    return writing, done, torch.where(writing[..., None], source, 0)


class RepriseHead(nn.Module):
    """A normalized lag choice only after a new pitched header."""

    def __init__(self, dim):
        super().__init__()
        self.choice = nn.Sequential(
            nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, sc.MAX_LAG + 1)
        )

    def forward(self, state, velocities, target):
        normal = F.pad(velocities, (0, sc.MAX_LAG + 1 - sc.DYNAMICS), value=-1e4)
        return torch.where(
            (target[..., sc.KIND] == sc.TRACK)[..., None],
            self.choice(state),
            normal,
        )
