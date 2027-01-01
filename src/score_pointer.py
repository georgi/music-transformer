"""Look up the content of candidate parts while choosing a reference.

The normal lag classifier gives a score for writing a new part or choosing
each lag. For every older occurrence of the chosen instrument, add a
query-key dot product to that lag. Its key is the transformer's state after
the last event of the older part, including parts played by reference. No
event in the current or a later measure can supply a key.

The grammar still decides whether a part can be named: meter must agree
and only its most recent occurrence can be referenced. Training retains
the original full-softmax loss, including the cost of illegal choices.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import score_codec as sc

VERSION = 1


def sources(target):
    """Return track offsets and 1-based indices into their table of keys.

    For a shifted target row j, hidden[j] has consumed everything up to but
    excluding that row. Thus a track ending just before header j uses
    hidden[j]. No reference label, link or note count enters the lookup.
    """
    batch, size = target.shape[:2]
    flat = target.flatten(0, 1)
    kind = flat[:, sc.KIND]
    headers = torch.where((kind != sc.NOTE) & (kind != sc.PAD))[0]
    tracks = kind[headers] == sc.TRACK
    starts = headers[tracks]
    ends = (
        F.pad(headers[1:], (0, 1), value=batch * size)[tracks]
        if len(headers)
        else headers
    )
    b = starts // size
    # A trailing incomplete part has no successor and is never read.
    ends = torch.minimum(ends, (b + 1) * size - 1)
    measure = flat[starts, sc.MEASURE]
    program = flat[starts, sc.A]
    index = starts.new_zeros((batch, sc.MAX_BARS + 1, sc.PROGRAMS + 1))
    index[b, measure, program] = torch.arange(1, len(starts) + 1, device=target.device)
    lag = torch.arange(1, sc.MAX_LAG + 1, device=target.device)
    past = (measure[:, None] - lag).clamp_min(0)
    candidates = index[b[:, None], past, program[:, None]]
    return starts, ends, candidates


class PartPointer(nn.Module):
    def __init__(self, width, dim):
        super().__init__()
        self.size = min(64, dim)
        self.query = nn.Sequential(
            nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, self.size, bias=False)
        )
        self.key = nn.Linear(width, self.size, bias=False)

    def match(self, queries, candidates):
        correction = torch.bmm(candidates, self.query(queries).unsqueeze(-1)).squeeze(
            -1
        )
        return F.pad(correction * (self.size**-0.5), (1, 0))

    def forward(self, logits, states, hidden, target, *, selected=False, last=False):
        """Correct either all field logits or just the flattened track subset."""
        starts, ends, candidates = sources(target)
        keys = self.key(hidden.flatten(0, 1)[ends])
        bank = F.pad(keys, (0, 0, 1, 0))
        if last:
            if not torch.all(target[:, -1, sc.KIND] == sc.TRACK):
                raise ValueError("The final query must be a track")
            candidates = candidates[starts % target.size(1) == target.size(1) - 1]
            selected = True
        queries = states if selected else states.flatten(0, 1)[starts]
        # Several queries reuse one key. Embedding lookup accumulates those
        # gradients in a stable order on CPU and skips the missing key at zero.
        choices = F.embedding(candidates, bank, padding_idx=0)
        change = self.match(queries, choices).to(logits.dtype)
        if selected:
            return logits + change
        return logits.flatten(0, 1).index_add(0, starts, change).view_as(logits)

    def remember(self, memory, hidden, row):
        if row[sc.KIND] in (sc.TRACK, sc.NOTE):
            memory[(row[sc.MEASURE], row[sc.PROGRAM])] = self.key(hidden)

    def prefill(self, memory, hidden, rows):
        kind = rows[:, sc.KIND]
        last = ((kind == sc.TRACK) | (kind == sc.NOTE)) & F.pad(
            kind[1:] != sc.NOTE, (0, 1), value=True
        )
        keys = self.key(hidden[last])
        for i, (bar, program) in enumerate(
            rows[last][:, [sc.MEASURE, sc.PROGRAM]].tolist()
        ):
            memory[(bar, program)] = keys[i]

    def step(self, logits, state, memory, bar, program):
        empty = state.new_zeros(self.size)
        choices = torch.stack(
            [
                memory.get((bar - lag, program), empty)
                for lag in range(1, sc.MAX_LAG + 1)
            ]
        )
        correction = self.match(state[None], choices[None])[0]
        return logits + correction.to(logits.dtype)
