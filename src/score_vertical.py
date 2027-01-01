"""Causal pitch context for instruments that sound together inside a bar.

The position is known at the time we predict a pitch. Collect two 12-bit
masks, one for attacks at this position and one for notes held into it.
Only consumed events may contribute. A reference contributes the exact
notes of its earlier part, including their durations. Bar lines reset both
masks, so a held note from an earlier bar is deliberately out of scope.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import score_codec as sc

VERSION = 1
FIELDS = 2
FULL = (1 << 12) - 1


class ActiveNotes:
    """Pitch classes are numbered relative to the first melodic pitch ID."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.struck = [0] * (sc.POSITIONS + 1)
        self.held = [0] * (sc.POSITIONS + 1)

    def at(self, pos):
        return self.struck[pos], self.held[pos]

    def add(self, pos, pitch, duration):
        # Duration IDs in this vocabulary count sixteenth-note ticks.
        bit = 1 << ((pitch - 1) % 12)
        self.struck[pos] |= bit
        for i in range(pos + 1, min(sc.POSITIONS + 1, pos + duration)):
            self.held[i] |= bit

    def restore(self, rows, root, size):
        for j in range(root + 1, root + 1 + size):
            note = rows[j]
            if note[sc.KIND] != sc.NOTE or note[sc.LINK] != root:
                raise ValueError("Reference must identify one complete earlier part")
            self.add(note[sc.A], note[sc.B], note[sc.DURATION])


def verify_vocabulary(codec):
    names = {i: k for k, i in codec.vocab.items()}
    pitched = [int(names[i].split("_")[1]) for i in codec.pitches[1:]]
    lengths = [
        list(map(int, names[i].split("_")[1].split("."))) for i in codec.durations[1:]
    ]
    if not np.all(np.diff(pitched) == 1) or any(
        res != 4 or 4 * beats + ticks != j
        for j, (beats, ticks, res) in enumerate(lengths, 1)
    ):
        raise ValueError("Expected semitone pitch IDs and quarter-beat durations")


def encode(raw, *, offset=0):
    """Derive two auxiliary inputs per row, before consuming that row's pitch."""
    state = ActiveNotes()
    out = np.zeros((len(raw), FIELDS), dtype=np.int16)
    rows = [[0] * sc.COLUMNS for _ in range(offset)] + raw.tolist()
    for i, row in enumerate(rows[offset:]):
        kind = row[sc.KIND]
        if kind == sc.BAR:
            state.clear()
        elif kind == sc.TRACK and row[sc.B] > sc.NEW and row[sc.A] != sc.DRUM:
            root, size = row[sc.LINK], row[sc.COUNT]
            if not (offset <= root and size > 0 and root + size < i + offset):
                raise ValueError("Reference points outside the consumed prefix")
            state.restore(rows, root, size)
        elif kind == sc.NOTE and row[sc.PROGRAM] != sc.DRUM:
            pos = row[sc.A]
            out[i] = state.at(pos)
            state.add(pos, row[sc.B], row[sc.DURATION])
    return out


def rotate(bits, shift):
    """Transpose the pitch classes without changing their onset or duration."""
    n = shift % 12
    wide = bits.int()
    return (((wide << n) | (wide >> (12 - n))) & FULL).to(bits.dtype)


def context(target):
    """Training supplies cached masks. Evaluation may pass full shifted scores."""
    if target.size(-1) == sc.COLUMNS + FIELDS:
        return target[..., sc.COLUMNS :]
    if target.size(-1) != sc.COLUMNS or target.ndim != 3:
        raise ValueError("Expected shifted score targets")
    masks = np.stack([encode(t, offset=1) for t in target.detach().cpu().numpy()])
    return torch.as_tensor(masks, dtype=torch.long, device=target.device)


def query_context(prefixes, target):
    """Rebuild the known context at a single onset for intervention studies."""
    y = target[None, None].expand(len(prefixes), 1, -1)
    if not torch.all((prefixes[:, 0, 0] == sc.BOS) | (prefixes[:, 0, 0] == sc.CONT)):
        raise ValueError("Supply the whole consumed prefix")
    return context(torch.cat([prefixes[:, 1:], y], 1))[:, -1]


class VerticalHead(nn.Module):
    """Learn a context-dependent score from intervals to candidate pitches.

    Each pitch class receives the same small network in its own frame.
    No interval has a prescribed sign. With no earlier sounding context the
    correction is exactly zero. The base head still chooses the register.
    """

    def __init__(self, width, dim=32):
        super().__init__()
        self.query = nn.Sequential(nn.RMSNorm(width, eps=1e-6), nn.Linear(width, dim))
        self.relative = nn.Sequential(
            nn.Linear(12 * FIELDS, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
        )
        classes = torch.arange(12)
        self.register_buffer(
            "bits", 1 << ((classes[:, None] + classes) % 12), persistent=False
        )
        self.register_buffer("indices", torch.arange(sc.PITCHES) % 12, persistent=False)

    def forward(self, logits, state, masks):
        # [..., candidate, attack or held, interval]. Relative pitch class 0
        # denotes either a unison or octave displacement from the candidate.
        occupied = (masks[..., None, :, None] & self.bits[:, None, :]) != 0
        features = self.relative(occupied.flatten(-2).to(state.dtype))
        query = self.query(state)
        adjustment = (features * query[..., None, :]).sum(-1) * (query.size(-1) ** -0.5)
        melodic = adjustment.index_select(-1, self.indices)
        return logits + F.pad(
            melodic.to(logits.dtype), (0, logits.size(-1) - sc.PITCHES)
        )
